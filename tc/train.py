"""Train CPPNs (several seeds in one batch) to paint an image, with TC, the paper's UFO, or no regulariser.
Also runs the later cat stages: --resume (polish), --sparsity (edge log-sum penalty), --prune (fixed wiring), --npix 0 (full image)."""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tc import cppn
from tc.regularisers import UFO, tc_terms, topk_schedule

p = argparse.ArgumentParser()
p.add_argument("--target", required=True)
p.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
p.add_argument("--method", choices=["tc", "ufo", "none"], required=True)
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=50000)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--decay", type=float, default=1.0, help="LR decays linearly to 0 over the last (1 - decay) of training")
p.add_argument("--npix", type=int, default=4096, help="pixels per step; 0 = full image")
p.add_argument("--init", type=float, default=0.5)
p.add_argument("--lam", type=float, default=3.0, help="regulariser strength")
p.add_argument("--k", type=int, default=5, help="TC neighbours per layer (fixed)")
p.add_argument("--k_first", type=float, default=0, help="TC depth schedule: k from k_first (layer 1) to k_last (last layer); 0 = off")
p.add_argument("--k_last", type=float, default=5)
p.add_argument("--all_layers", type=int, default=0, help="TC: rank neighbours on all layers' teacher activations together")
p.add_argument("--floor", type=float, default=0.06, help="TC variance-floor weight (x strength); 0 = off")
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--teacher_step", type=int, default=1000)
p.add_argument("--ramp", default="1000,2000", help="regulariser off before the first step, full from the second")
p.add_argument("--sel", default="1.0,0.1,20000", help="UFO selectivity: start, end fraction, steps")
p.add_argument("--ufo_lr", type=float, default=1e-3)
p.add_argument("--resume", default=None, help="comma-separated run dirs, one per seed")
p.add_argument("--prune", type=float, default=0, help="with --resume: drop edges with |w| x RMS(source) below this, keep wiring fixed")
p.add_argument("--sparsity", type=float, default=0, help="edge log-sum penalty weight: sum log(1 + |w| / 0.03)")
p.add_argument("--sparsity_ramp", default="0,20000")
p.add_argument("--compile", type=int, default=1)
a = p.parse_args()

dev = "cuda"
seeds = [int(s) for s in a.seeds.split(",")]
S, L, C = len(seeds), cppn.LAYERS, cppn.C
x_full, y_full = cppn.inputs(256, dev), cppn.target(a.target, dev)
N = x_full.shape[0]

theta, ufo_layers = [], []
for s in seeds:
    theta.append(cppn.init(s, a.init))
    ufo_layers.append(UFO.new_layers(L, C))
theta = [torch.nn.Parameter(torch.stack([w[i] for w in theta]).to(dev)) for i in range(L + 1)]
ufo = UFO(ufo_layers).to(dev)
masks = None
if a.resume:
    cks = [torch.load(f"{r}/final.pt", map_location=dev) for r in a.resume.split(",")]
    with torch.no_grad():
        for i, q in enumerate(theta):
            q.copy_(torch.stack([ck["theta"][i] for ck in cks]))
        if all("ufo" in ck for ck in cks):
            for q, v in zip(ufo.parameters(), zip(*[ck["ufo"] for ck in cks])):
                q.copy_(torch.stack(v))
    if a.prune > 0:
        with torch.no_grad():
            Wp = [q.clone() for q in theta]
            for _ in range(20):
                feats = torch.cat([cppn.forward(Wp, x_full[j:j + 4096])[1] for j in range(0, N, 4096)], 2)
                rms = [x_full.pow(2).mean(0).sqrt()[None].expand(S, -1)] + list(feats.pow(2).mean(2).sqrt().unbind(1))
                used = [None] * L
                used[L - 1] = (Wp[L] != 0).any(2)
                for l in range(L - 2, -1, -1):
                    used[l] = (Wp[l + 1] != 0).any(2)
                new = [w * ((w.abs() * rms[i][:, :, None] > a.prune) & (used[i][:, None, :] if i < L else True)) for i, w in enumerate(Wp)]
                done = all(torch.equal(u, v) for u, v in zip(new, Wp))
                Wp = new
                if done:
                    break
            masks = [(w != 0).float() for w in Wp]
            for q, m in zip(theta, masks):
                q.mul_(m)

opt = torch.optim.Adam(theta, lr=a.lr)
opt_u = torch.optim.Adam(ufo.parameters(), lr=a.ufo_lr)
teacher = [q.detach().clone() for q in theta]
ks = topk_schedule(a.k_first, a.k_last, L) if a.k_first > 0 else [a.k] * L
r0, r1 = (int(v) for v in a.ramp.split(","))
s0, s1, s_steps = (float(v) for v in a.sel.split(","))
g0, g1 = (int(v) for v in a.sparsity_ramp.split(","))
if a.resume or a.method == "ufo":
    r0 = r1 = 0  # polish / sparsify / refine stages and the UFO: regulariser on from step 0
if a.resume:
    a.teacher_step = 0  # teacher restarts from the loaded weights, EMA from step 1


def lam_at(t):
    return 0.0 if t < r0 else a.lam if t >= r1 else a.lam * (t - r0) / (r1 - r0)


def loss_fn(theta, teacher, uW, uB, x, y, lam, k_sel, gr):
    out, F = cppn.forward(theta, x)
    mse = ((cppn.rgb(out) - y) ** 2).mean((1, 2))
    total, aux = mse, torch.zeros_like(mse)
    if a.method == "tc":
        with torch.no_grad():
            Ft = cppn.forward(teacher, x)[1]
        con, flo = tc_terms(F, Ft, ks, bool(a.all_layers))
        total, aux = total + lam * (con + a.floor * flo), con
    elif a.method == "ufo":
        rec, sel = UFO.terms(F, k_sel, uW, uB)
        total, aux = total + lam * rec + sel, rec
    if a.sparsity:
        total = total + gr * a.sparsity * sum(torch.log1p(w.abs() / 0.03).sum((1, 2)) for w in theta)
    return total.sum(), mse.detach(), aux.detach()


step = torch.compile(loss_fn, dynamic=False) if a.compile and a.method != "ufo" else loss_fn  # UFO runs eager: compile breaks its AE gradients with several seeds
dirs = [f"{a.out}/s{s}" for s in seeds]
for d in dirs:
    os.makedirs(d, exist_ok=True)
    json.dump(vars(a), open(f"{d}/args.json", "w"), indent=1)
logs = [[] for _ in seeds]
use_tc = a.method == "tc" and a.lam > 0
for t in range(a.steps + 1):
    if use_tc:
        with torch.no_grad():
            if t == a.teacher_step and t > 0:
                for q_t, q in zip(teacher, theta):
                    q_t.copy_(q)
            elif t > a.teacher_step and a.ema > 0:
                for q_t, q in zip(teacher, theta):
                    q_t.mul_(a.ema).add_(q, alpha=1 - a.ema)
    if a.npix:
        i = torch.randperm(N, device=dev)[:a.npix]
        x, y = x_full[i], y_full[i]
    else:
        x, y = x_full, y_full
    frac = s1 if t >= s_steps else s0 + (s1 - s0) * t / s_steps
    k_sel = torch.tensor(max(1, round(frac * x.shape[0])), device=dev)
    gr = 0.0 if t < g0 else 1.0 if t >= g1 else (t - g0) / (g1 - g0)
    total, mse, aux = step(theta, teacher, list(ufo.W), list(ufo.B), x, y, torch.tensor(lam_at(t), device=dev), k_sel, torch.tensor(gr, device=dev))
    opt.zero_grad(set_to_none=True); opt_u.zero_grad(set_to_none=True)
    total.backward()
    if t % 10000 == 0:
        print(f"step {t} image_mse {mse.mean().item():.4f}", flush=True)
    if t % 1000 == 0:
        for j in range(S):
            logs[j].append(dict(step=t, batch_mse=mse[j].item(), reg=aux[j].item(), lam=lam_at(t)))
    if t == a.steps:
        break
    if masks:
        for q, m in zip(theta, masks):
            q.grad.mul_(m)
    gn = torch.sqrt(sum(q.grad.pow(2).flatten(1).sum(1) for q in theta)).clamp_min(1e-12)
    for q in theta:
        q.grad /= gn.view(-1, 1, 1)                     # unit-norm gradient per seed
    t_dec = a.decay * a.steps
    for g in opt.param_groups:
        g["lr"] = a.lr * (1.0 if t < t_dec else max(0.0, 1 - (t - t_dec) / max(1.0, a.steps - t_dec)))
    opt.step()
    if a.method == "ufo":
        opt_u.step()
    if masks:
        with torch.no_grad():
            for q, m in zip(theta, masks):
                q.mul_(m)

mse, sym, early = cppn.metrics([q.detach() for q in theta], a.target)
for j, d in enumerate(dirs):
    edges = int(sum((q[j] != 0).sum() for q in theta))
    torch.save(dict(theta=[q[j].detach().cpu() for q in theta], ufo=[q[j].detach().cpu() for q in ufo.parameters()]), f"{d}/final.pt")
    json.dump(dict(image_mse=float(mse[j]), symmetry=float(sym[j]), early_symmetry=float(early[j]), edges=edges), open(f"{d}/metrics.json", "w"))
    json.dump(logs[j], open(f"{d}/log.json", "w"))
print("done", a.out, [round(float(v), 4) for v in mse], [round(float(v), 3) for v in sym])
