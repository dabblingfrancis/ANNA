"""Result 1 tables from runs/images/<image>/<method>/s<seed>/metrics.json: per-seed TSV and paired ANNA-vs-UFO statistics."""
import glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon, binomtest

root = sys.argv[1] if len(sys.argv) > 1 else "runs/images"
out = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(out, exist_ok=True)
SETTING = {"anna": "ANNA strength {lam}, top-k {kf:g}->{kl:g} over depth", "ufo": "paper's UFO (recipe A): AE bottleneck 4, lambda 0.3, selectivity 1->0.1 over 20k",
           "none": "no regulariser"}
rows = ["image\tmethod\tsetting\tseed\timage_mse\tsymmetry\tearly_symmetry"]
D = {}
for img in ("butterfly", "skull", "cat"):
    for m in ("anna", "ufo", "none"):
        for d in sorted(glob.glob(f"{root}/{img}/{m}/s*"), key=lambda p: int(p.rsplit("s", 1)[1])):
            r, a = json.load(open(f"{d}/metrics.json")), json.load(open(f"{d}/args.json"))
            s = int(d.rsplit("s", 1)[1])
            D[img, m, s] = r
            setting = SETTING[m].format(lam=a["lam"], kf=a.get("k_first", 0), kl=a.get("k_last", 0))
            rows.append(f"{img}\t{m}\t{setting}\t{s}\t{r['image_mse']:.6f}\t{r['symmetry']:.4f}\t{r['early_symmetry']:.4f}")
open(f"{out}/images_per_seed.tsv", "w").write("\n".join(rows) + "\n")

S = ["image\tmetric\tanna_mean\tufo_mean\tnone_mean\tanna_median\tufo_median\tnone_median\tanna_better_seeds\twilcoxon_p"]
pool = {k: [0, 0] for k in ("symmetry", "early_symmetry", "image_mse")}
for img in ("butterfly", "skull", "cat"):
    seeds = sorted(s for (i, m, s) in D if i == img and m == "anna" and (i, "ufo", s) in D)
    for k in ("symmetry", "early_symmetry", "image_mse"):
        v = {m: np.array([D[img, m, s][k] for s in seeds]) for m in ("anna", "ufo", "none")}
        better = int(((v["anna"] < v["ufo"]) if k == "image_mse" else (v["anna"] > v["ufo"])).sum())
        pool[k][0] += better; pool[k][1] += len(seeds)
        S.append(f"{img}\t{k}\t" + "\t".join(f"{v[m].mean():.4f}" for m in v) + "\t" + "\t".join(f"{np.median(v[m]):.4f}" for m in v)
                 + f"\t{better}/{len(seeds)}\t{wilcoxon(v['anna'], v['ufo']).pvalue:.3g}")
for k, (b, n) in pool.items():
    S.append(f"all\t{k} (pooled)\t\t\t\t\t\t\t{b}/{n}\t{binomtest(b, n).pvalue:.3g}")
open(f"{out}/images_summary.tsv", "w").write("\n".join(S) + "\n")
print("\n".join(S))
