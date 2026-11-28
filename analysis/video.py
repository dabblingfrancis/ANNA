"""Video frames from snapshots.pt. Usage: video.py OUT name:run_dir[,run_dir...] ...  (run dirs incl. /s<seed>, stages in order).
Writes OUT/panels/<name>/stepSSSSSS_{painting,node_maps}.jpg, OUT/metrics_over_time.tsv, OUT/weights_<name>.npz.
Frames: organise (to 50k) every 50 steps to 2k, 200 to 10k, then 1,000; later stages every 1,000."""
import os, sys
import numpy as np, torch, matplotlib
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anna import cppn

out, dev, bwr = sys.argv[1], "cuda", matplotlib.colormaps["bwr"]
xp, xm = cppn.inputs(128, dev), cppn.inputs(32, dev)
keep = lambda s: s % 1000 == 0 if s > 50000 else (s <= 2000 and s % 50 == 0) or (2000 < s <= 10000 and s % 200 == 0) or s % 1000 == 0
rows = ["global_step\tstage\tnetwork\timage_mse\tsymmetry\tearly_symmetry"]
for spec in sys.argv[2:]:
    name, dirs = spec.split(":")
    os.makedirs(f"{out}/panels/{name}", exist_ok=True)
    steps, W = [], []
    for stage, d in enumerate(dirs.split(","), 1):
        sn = torch.load(f"{d}/snapshots.pt")
        for st, th in zip(sn["steps"], sn["theta"]):
            if not keep(st) or (steps and st <= steps[-1]):
                continue
            Ws = [w.to(dev)[None] for w in th]
            steps.append(st); W.append([w.numpy() for w in th])
            with torch.no_grad():
                img = cppn.rgb(cppn.forward(Ws, xp)[0])[0].reshape(128, 128, 3).cpu().numpy()
                F = cppn.forward(Ws, xm)[1][0]
                M = torch.zeros(cppn.LAYERS + 1, cppn.C, 32, 32, device=dev)
                M[0, :3] = xm[:, :3].T.reshape(3, 32, 32)                     # inputs row: y, x, distance
                M[1:] = F.permute(0, 2, 1).reshape(cppn.LAYERS, cppn.C, 32, 32)
                mse, sym, early = cppn.metrics(Ws, "cat")
            M = M.cpu().numpy(); grid = np.ones((17 * 34, cppn.C * 34, 3))
            for r in range(17):
                for c in range(cppn.C):
                    m = M[r, c] - M[r, c].mean(); a = np.abs(m).max()
                    if a > 1e-5 and not (r == 0 and c >= 3):
                        grid[r * 34 + 1:r * 34 + 33, c * 34 + 1:c * 34 + 33] = bwr(0.5 + 0.5 * m / a)[..., :3]
            Image.fromarray((img * 255).clip(0, 255).astype(np.uint8)).save(f"{out}/panels/{name}/step{st:06d}_painting.jpg", quality=88)
            Image.fromarray((grid * 255).astype(np.uint8)).resize((cppn.C * 17, 17 * 17), Image.LANCZOS).save(f"{out}/panels/{name}/step{st:06d}_node_maps.jpg", quality=88)
            rows.append(f"{st}\t{stage}\t{name}\t{mse.item():.6f}\t{sym.item():.4f}\t{early.item():.4f}")
    np.savez_compressed(f"{out}/weights_{name}.npz", steps=np.array(steps), **{f"W{i}": np.stack([w[i] for w in W]) for i in range(len(W[0]))})
open(f"{out}/metrics_over_time.tsv", "w").write("\n".join(rows) + "\n")
