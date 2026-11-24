"""Result 1 tables from runs/images/<image>/<method>/s<seed>/metrics.json: per-seed TSV and paired TC-vs-UFO statistics."""
import glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon, binomtest

root = sys.argv[1] if len(sys.argv) > 1 else "runs/images"
out = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(out, exist_ok=True)
SETTING = {"tc": "TC strength 3, top-k 128->5 over depth, variance floor {floor}", "ufo": "paper's UFO (recipe A): AE bottleneck 4, lambda 0.3, selectivity 1->0.1 over 20k",
           "none": "no regulariser"}
rows = ["image\tmethod\tsetting\tseed\timage_mse\tsymmetry\tearly_symmetry\tkeeps_colour"]
D = {}
for img in ("butterfly", "skull", "cat", "apple"):
    for m in ("tc", "ufo", "none"):
        for d in sorted(glob.glob(f"{root}/{img}/{m}/s*"), key=lambda p: int(p.rsplit("s", 1)[1])):
            r, a = json.load(open(f"{d}/metrics.json")), json.load(open(f"{d}/args.json"))
            s = int(d.rsplit("s", 1)[1])
            D[img, m, s] = r
            col = ("yes" if r["image_mse"] < 0.015 else "no") if img == "apple" else ""
            setting = SETTING[m].format(floor="on (0.06)" if a["floor"] > 0 else "off")
            rows.append(f"{img}\t{m}\t{setting}\t{s}\t{r['image_mse']:.6f}\t{r['symmetry']:.4f}\t{r['early_symmetry']:.4f}\t{col}")
open(f"{out}/images_per_seed.tsv", "w").write("\n".join(rows) + "\n")

S = ["image\tmetric\ttc_mean\tufo_mean\tnone_mean\ttc_median\tufo_median\tnone_median\ttc_better_seeds\twilcoxon_p"]
pool = {k: [0, 0] for k in ("symmetry", "early_symmetry", "image_mse")}
for img in ("butterfly", "skull", "cat", "apple"):
    seeds = sorted(s for (i, m, s) in D if i == img and m == "tc" and (i, "ufo", s) in D)
    for k in ("symmetry", "early_symmetry", "image_mse"):
        v = {m: np.array([D[img, m, s][k] for s in seeds]) for m in ("tc", "ufo", "none")}
        better = int(((v["tc"] < v["ufo"]) if k == "image_mse" else (v["tc"] > v["ufo"])).sum())
        pool[k][0] += better; pool[k][1] += len(seeds)
        S.append(f"{img}\t{k}\t" + "\t".join(f"{v[m].mean():.4f}" for m in v) + "\t" + "\t".join(f"{np.median(v[m]):.4f}" for m in v)
                 + f"\t{better}/{len(seeds)}\t{wilcoxon(v['tc'], v['ufo']).pvalue:.3g}")
    if img == "apple":
        S.append("apple\tkeeps_colour\t" + "\t".join(str(sum(D['apple', m, s]['image_mse'] < 0.015 for s in seeds)) for m in ("tc", "ufo", "none")) + "\t\t\t\t\t")
for k, (b, n) in pool.items():
    S.append(f"all\t{k} (pooled)\t\t\t\t\t\t\t{b}/{n}\t{binomtest(b, n).pvalue:.3g}")
open(f"{out}/images_summary.tsv", "w").write("\n".join(S) + "\n")
print("\n".join(S))
