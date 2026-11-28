"""Train CPPNs (several seeds in one batch) to paint an image, with ANNA, the paper's UFO, or no regulariser.
--resume continues earlier runs (the cat's polish stages)."""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anna import cppn
from anna.regularisers import UFO, anna_loss, topk_schedule

p = argparse.ArgumentParser()
p.add_argument("--target", required=True)
p.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
p.add_argument("--method", choices=["anna", "ufo", "none"], required=True)
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=50000)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--decay", type=float, default=1.0, help="LR decays linearly to 0 over the last (1 - decay) of training")
p.add_argument("--npix", type=int, default=4096, help="pixels per step; 0 = full image")
p.add_argument("--init", type=float, default=0.5)
p.add_argument("--lam", type=float, default=0.3, help="regulariser strength")
p.add_argument("--k_first", type=float, default=128, help="ANNA neighbours in layer 1, geometric down to --k_last in the last layer")
p.add_argument("--k_last", type=float, default=5)
p.add_argument("--ramp", default="1000,2000", help="regulariser off before the first step, full from the second")
p.add_argument("--sel", default="1.0,0.1,20000", help="UFO selectivity: start, end fraction, steps")
p.add_argument("--ufo_lr", type=float, default=1e-3)
p.add_argument("--resume", default=None, help="comma-separated run dirs, one per seed")
p.add_argument("--snapshots", type=int, default=0, help="save weights during training (every 25 steps to 2k, 100 to 10k, then 500) to snapshots.pt")
p.add_argument("--snap_offset", type=int, default=0, help="global step of this run's step 0, for snapshots")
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
if a.resume:
    cks = [torch.load(f"{r}/final.pt", map_location=dev) for r in a.resume.split(",")]
    with torch.no_grad():
        for i, q in enumerate(theta):
            q.copy_(torch.stack([ck["theta"][i] for ck in cks]))
        if all("ufo" in ck for ck in cks):
            for q, v in zip(ufo.parameters(), zip(*[ck["ufo"] for ck in cks])):
                q.copy_(torch.stack(v))

opt = torch.optim.Adam(theta, lr=a.lr)
opt_u = torch.optim.Adam(ufo.parameters(), lr=a.ufo_lr)
ks = topk_schedule(a.k_first, a.k_last, L)
r0, r1 = (int(v) for v in a.ramp.split(","))
s0, s1, s_steps = (float(v) for v in a.sel.split(","))
if a.resume or a.method == "ufo":
    r0 = r1 = 0  # polish stages and the UFO: regulariser on from step 0


def lam_at(t):
    return 0.0 if t < r0 else a.lam if t >= r1 else a.lam * (t - r0) / (r1 - r0)


def loss_fn(theta, uW, uB, x, y, lam, k_sel):
    out, F = cppn.forward(theta, x)
    mse = ((cppn.rgb(out) - y) ** 2).mean((1, 2))
    total, aux = mse, torch.zeros_like(mse)
    if a.method == "anna":
        con = anna_loss(F, ks)
        total, aux = total + lam * con, con
    elif a.method == "ufo":
        rec, sel = UFO.terms(F, k_sel, uW, uB)
        total, aux = total + lam * rec + sel, rec
    return total.sum(), mse.detach(), aux.detach()


dirs = [f"{a.out}/s{s}" for s in seeds]
for d in dirs:
    os.makedirs(d, exist_ok=True)
    json.dump(vars(a), open(f"{d}/args.json", "w"), indent=1)
logs = [[] for _ in seeds]
snap_at = set(range(0, 2001, 25)) | set(range(2000, 10001, 100)) | set(range(10000, a.steps + 1, 500)) | {a.steps} if a.snapshots else set()
snaps = []
for t in range(a.steps + 1):
    if t in snap_at:
        snaps.append((a.snap_offset + t, [q.detach().cpu().clone() for q in theta]))
    if a.npix:
        i = torch.randperm(N, device=dev)[:a.npix]
        x, y = x_full[i], y_full[i]
    else:
        x, y = x_full, y_full
    frac = s1 if t >= s_steps else s0 + (s1 - s0) * t / s_steps
    k_sel = torch.tensor(max(1, round(frac * x.shape[0])), device=dev)
    total, mse, aux = loss_fn(theta, list(ufo.W), list(ufo.B), x, y, torch.tensor(lam_at(t), device=dev), k_sel)
    opt.zero_grad(set_to_none=True); opt_u.zero_grad(set_to_none=True)
    total.backward()
    if t % 10000 == 0:
        print(f"step {t} image_mse {mse.mean().item():.4f}", flush=True)
    if t % 1000 == 0:
        for j in range(S):
            logs[j].append(dict(step=t, batch_mse=mse[j].item(), reg=aux[j].item(), lam=lam_at(t)))
    if t == a.steps:
        break
    gn = torch.sqrt(sum(q.grad.pow(2).flatten(1).sum(1) for q in theta)).clamp_min(1e-12)
    for q in theta:
        q.grad /= gn.view(-1, 1, 1)                     # unit-norm gradient per seed
    t_dec = a.decay * a.steps
    for g in opt.param_groups:
        g["lr"] = a.lr * (1.0 if t < t_dec else max(0.0, 1 - (t - t_dec) / max(1.0, a.steps - t_dec)))
    opt.step()
    if a.method == "ufo":
        opt_u.step()

for j, d in enumerate(dirs):
    if snaps:
        torch.save(dict(steps=[t for t, _ in snaps], theta=[[w[j] for w in th] for _, th in snaps]), f"{d}/snapshots.pt")
    torch.save(dict(theta=[q[j].detach().cpu() for q in theta], ufo=[q[j].detach().cpu() for q in ufo.parameters()]), f"{d}/final.pt")
    json.dump(logs[j], open(f"{d}/log.json", "w"))
mse, sym, early = (torch.cat(v) for v in zip(*[cppn.metrics([q[j:j + 1].detach() for q in theta], a.target) for j in range(S)]))
for j, d in enumerate(dirs):
    json.dump(dict(image_mse=float(mse[j]), symmetry=float(sym[j]), early_symmetry=float(early[j])), open(f"{d}/metrics.json", "w"))
print("done", a.out, [round(float(v), 4) for v in mse], [round(float(v), 3) for v in sym])
