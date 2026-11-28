"""Shared-offset check: per method, the share of each layer's activation energy in the batch-mean vector, and the cosine of
random pixel pairs (raw activations). Usage: offset_share.py name:runs_root[/<image>] ...  (root holds <image>/s<seed> or s<seed>)."""
import glob, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anna import cppn

x, g = cppn.inputs(256, "cuda"), torch.Generator(device="cuda").manual_seed(0)
print("image\tmethod\tseeds\toffset_share\trandom_pair_cosine")
for img in ("butterfly", "skull", "cat"):
    for spec in sys.argv[1:]:
        name, root = spec.split(":")
        sh, cs = [], []
        for d in sorted(glob.glob(root.replace("<image>", img) + "/s*")):
            th = [w.float().cuda()[None] for w in torch.load(f"{d}/final.pt", map_location="cpu")["theta"]]
            with torch.no_grad():
                F = cppn.forward(th, x)[1]
                sh.append((F.mean(2).pow(2).sum(-1) / F.pow(2).sum(-1).mean(2).clamp_min(1e-12)).nanmean().item())
                Fn = torch.nn.functional.normalize(F, dim=-1)
                i, j = (torch.randint(0, F.shape[2], (4096,), device="cuda", generator=g) for _ in range(2))
                cs.append((Fn[:, :, i] * Fn[:, :, j]).sum(-1).mean().item())
        print(f"{img}\t{name}\t{len(sh)}\t{np.nanmean(sh):.3f}\t{np.nanmean(cs):.3f}")
