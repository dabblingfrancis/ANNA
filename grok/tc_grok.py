"""Grokking x / y mod 97 with the paper's code (github.com/fl97inc/are-ufos-real, unchanged; set UFO_REPO to its path).
--method baseline / ufo run the paper's own training function. --method tc runs the same loop with the UFO replaced by TC on the
same representation: per example and layer, the "=" token's attention weights (4 heads x 5 keys) or MLP hidden units."""
import argparse, copy, math, os, sys, time
from pathlib import Path
sys.path.insert(0, os.environ.get("UFO_REPO", str(Path(__file__).resolve().parents[1] / "third_party" / "are-ufos-real")))
import torch
import torch.nn.functional as F
from ufo.config import EVALUATE_EVERY_STEPS, GROK_ACCURACY_THRESHOLD, ExperimentConfig, canonical_lambda, canonical_max_steps, canonical_schedule, lambda_at_step
from ufo.data import BatchStream, build_data, readout_position
from ufo.model import ArithmeticTransformer
import ufo.training as T

p = argparse.ArgumentParser()
p.add_argument("--method", choices=["baseline", "ufo", "tc"], required=True)
p.add_argument("--modality", choices=["attention", "mlp"], default="attention")
p.add_argument("--seed", type=int, required=True)
p.add_argument("--wd", type=float, default=0.03)
p.add_argument("--lam", type=float, default=3.0, help="TC strength (UFO: the paper's value)")
p.add_argument("--k_first", type=float, default=128)
p.add_argument("--k_last", type=float, default=5)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--snap", type=int, default=250)
p.add_argument("--floor", type=float, default=0.06)
p.add_argument("--max_steps", type=int, default=None)
p.add_argument("--out", required=True)
a = p.parse_args()
steps = a.max_steps or canonical_max_steps(a.wd)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

if a.method != "tc":
    cfg = ExperimentConfig(seed=a.seed, treatment="baseline", weight_decay=a.wd, max_steps=steps) if a.method == "baseline" else \
        ExperimentConfig(seed=a.seed, treatment="scheduled", weight_decay=a.wd, max_steps=steps, family="intercomponent", modality=a.modality,
                         lambda_value=canonical_lambda("intercomponent", a.modality), schedule=canonical_schedule("intercomponent"))
    made = []
    class Rec(ArithmeticTransformer):
        def __init__(self, *x, **k):
            super().__init__(*x, **k); made.append(self)
    T.ArithmeticTransformer = Rec
    path = T.train_experiment(cfg, out, "auto")
    torch.save({"model": made[-1].state_dict()}, str(path).replace(".csv", ".pt"))
    sys.exit()


def rows(o, tokens):
    pos = readout_position(tokens)
    return [r[:, pos] if a.modality == "mlp" else r[:, :, pos, :pos + 1].reshape(r.shape[0], -1) for r in o.layer_representations]


def tc(S_rows, T_rows):
    L, con, flo = len(S_rows), 0.0, 0.0
    for l, (S, Tt) in enumerate(zip(S_rows, T_rows)):
        k = round(math.exp(math.log(a.k_first) + l / max(1, L - 1) * (math.log(a.k_last) - math.log(a.k_first))))
        with torch.no_grad():
            Tn = F.normalize(Tt.float(), dim=1, eps=1e-8); sim = Tn @ Tn.T; sim.fill_diagonal_(-2.0)
            nb = sim.topk(min(k, S.shape[0] - 1), dim=1).indices
        Sn = F.normalize(S, dim=1, eps=1e-8)
        con = con + ((Sn[:, None] - Sn[nb]) ** 2).sum(-1).mean()
        sd = S.std(0, unbiased=False)
        flo = flo + F.relu(0.25 - sd / sd.mean().detach().clamp_min(1e-8)).mean()   # floor on std relative to the layer's mean std
    return con / L, flo / L


dev = T.resolve_device("auto")
data = build_data(seed=0)
T.set_seed(a.seed)
model = ArithmeticTransformer().to(dev)
opt = T.build_transformer_optimizer(model, a.wd, dev)
batches = BatchStream(data.train, dev, ExperimentConfig(seed=a.seed, treatment="baseline", weight_decay=a.wd, max_steps=steps).batch_seed)
teacher = copy.deepcopy(model).requires_grad_(False)
name = f"seed{a.seed:02d}-tc-{a.modality}-wd{a.wd:g}-lam{a.lam:g}-k{a.k_first:g}to{a.k_last:g}"
log, step, grok = [], 0, None
for x, y in batches:
    step += 1
    lam = lambda_at_step(a.lam, step)
    o = model(x, capture=a.modality if lam > 0 else None)
    task, acc = T.task_loss_and_accuracy(o, y)
    loss = task
    if lam > 0:
        with torch.no_grad():
            ot = teacher(x, capture=a.modality)
        con, flo = tc(rows(o, x), rows(ot, x))
        loss = task + lam * (con + a.floor * flo)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        if step == a.snap:
            teacher.load_state_dict(model.state_dict())
        elif step > a.snap:
            for pt, ps in zip(teacher.parameters(), model.parameters()):
                pt.lerp_(ps, 1 - a.ema)
    T.set_learning_rate(opt, T.learning_rate(step))
    if step % EVALUATE_EVERY_STEPS == 0 or step >= steps:
        vl, va = T.evaluate(model, data, dev)
        grok = step if va >= GROK_ACCURACY_THRESHOLD else None
        log.append(dict(seed=a.seed, treatment="tc", modality=a.modality, weight_decay=a.wd, step=step, validation_accuracy=va,
                        train_accuracy=float(acc), task_loss=float(task), grok_step=grok, event=int(grok is not None)))
    if grok is not None or step >= steps:
        break
for r in log:
    r["stop_step"] = step
T.write_metrics(out / f"{name}.csv", log)
torch.save({"model": model.state_dict(), "teacher": teacher.state_dict()}, out / f"{name}.pt")
print(name, "grok_step", grok)
