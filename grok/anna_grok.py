"""Grokking x / y mod 97 with the paper's code (github.com/fl97inc/are-ufos-real, unchanged; set UFO_REPO to its path).
--method baseline / ufo run the paper's own training function. --method anna runs the same loop with the UFO replaced by ANNA on the
same representation: per example and layer, the "=" token's attention weights (4 heads x 5 keys) or MLP hidden units."""
import argparse, math, os, sys, time
from pathlib import Path
sys.path.insert(0, os.environ.get("UFO_REPO", str(Path(__file__).resolve().parents[1] / "third_party" / "are-ufos-real")))
import torch
import torch.nn.functional as F
from ufo.config import EVALUATE_EVERY_STEPS, GROK_ACCURACY_THRESHOLD, ExperimentConfig, canonical_lambda, canonical_max_steps, canonical_schedule, lambda_at_step
from ufo.data import BatchStream, build_data, readout_position
from ufo.model import ArithmeticTransformer
import ufo.training as T

p = argparse.ArgumentParser()
p.add_argument("--method", choices=["baseline", "ufo", "anna"], required=True)
p.add_argument("--modality", choices=["attention", "mlp"], default="attention")
p.add_argument("--seed", type=int, required=True)
p.add_argument("--wd", type=float, default=0.03)
p.add_argument("--lam", type=float, default=1.0, help="ANNA strength (UFO: the paper's value)")
p.add_argument("--k_first", type=float, default=384)
p.add_argument("--k_last", type=float, default=5)
p.add_argument("--max_steps", type=int, default=None)
p.add_argument("--out", required=True)
a = p.parse_args()
steps = a.max_steps or canonical_max_steps(a.wd)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

if a.method != "anna":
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


def anna(rows_):
    """Per layer: batch-normalise each dim over the batch, L2-normalise each row, pull each row towards its k_l nearest rows."""
    L, con = len(rows_), 0.0
    for l, R in enumerate(rows_):
        k = round(math.exp(math.log(a.k_first) + l / max(1, L - 1) * (math.log(a.k_last) - math.log(a.k_first))))
        Z = F.normalize((R - R.mean(0)) / R.std(0, unbiased=False).clamp_min(1e-6), dim=1, eps=1e-8)
        with torch.no_grad():
            sim = Z @ Z.T; sim.fill_diagonal_(-2.0)
            nb = sim.topk(min(k, Z.shape[0] - 1), dim=1).indices
        con = con + ((Z[:, None] - Z[nb]) ** 2).sum(-1).mean()
    return con / L


dev = T.resolve_device("auto")
data = build_data(seed=0)
T.set_seed(a.seed)
model = ArithmeticTransformer().to(dev)
opt = T.build_transformer_optimizer(model, a.wd, dev)
batches = BatchStream(data.train, dev, ExperimentConfig(seed=a.seed, treatment="baseline", weight_decay=a.wd, max_steps=steps).batch_seed)
name = f"seed{a.seed:02d}-anna-{a.modality}-wd{a.wd:g}-lam{a.lam:g}-k{a.k_first:g}to{a.k_last:g}"
log, step, grok = [], 0, None
for x, y in batches:
    step += 1
    lam = lambda_at_step(a.lam, step)
    o = model(x, capture=a.modality if lam > 0 else None)
    task, acc = T.task_loss_and_accuracy(o, y)
    loss = task
    if lam > 0:
        loss = task + lam * anna(rows(o, x))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    T.set_learning_rate(opt, T.learning_rate(step))
    if step % EVALUATE_EVERY_STEPS == 0 or step >= steps:
        vl, va = T.evaluate(model, data, dev)
        grok = step if va >= GROK_ACCURACY_THRESHOLD else None
        log.append(dict(seed=a.seed, treatment="anna", modality=a.modality, weight_decay=a.wd, step=step, validation_accuracy=va,
                        train_accuracy=float(acc), task_loss=float(task), grok_step=grok, event=int(grok is not None)))
    if grok is not None or step >= steps:
        break
for r in log:
    r["stop_step"] = step
T.write_metrics(out / f"{name}.csv", log)
torch.save({"model": model.state_dict()}, out / f"{name}.pt")
print(name, "grok_step", grok)
