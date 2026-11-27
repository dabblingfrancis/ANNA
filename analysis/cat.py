"""Result 2 table: every stage of both showcase cats -> results/cat_stages.tsv."""
import glob, json, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else "runs/cat"
out = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(out, exist_ok=True)
rows = ["cat\tstage\tseed\tstrength\tlr\tsteps\timage_mse\tsymmetry\tearly_symmetry"]
for name in ("anna", "ufo"):
    for stage in ("1_organise", "2_polish", "3_polish"):
        for d in sorted(glob.glob(f"{root}/{name}/{stage}/s*")):
            if stage == "1_organise" and not os.path.exists(d.replace("1_organise", "2_polish")):
                continue  # keep only the continued seed
            r, a = json.load(open(f"{d}/metrics.json")), json.load(open(f"{d}/args.json"))
            rows.append(f"{name}\t{stage}\t{d.rsplit('s', 1)[1]}\t{a['lam']}\t{a['lr']}\t{a['steps']}\t{r['image_mse']:.6f}\t{r['symmetry']:.4f}\t{r['early_symmetry']:.4f}")
open(f"{out}/cat_stages.tsv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
