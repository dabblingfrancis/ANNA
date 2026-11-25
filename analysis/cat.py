"""Result 2 table: every stage of both cats -> results/cat_stages.tsv."""
import glob, json, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else "runs/cat"
out = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(out, exist_ok=True)
rows = ["cat\tstage\tseed\tmethod\tstrength\tlr\tsteps\tsparsity\timage_mse\tsymmetry\tearly_symmetry\tedges"]
for name in ("tc", "ufo"):
    for stage in ("1_organise", "2_polish", "3_polish", "4_sparsify", "4_prune", "5_refine"):
        for d in sorted(glob.glob(f"{root}/{name}/{stage}/s*")):
            r, a = json.load(open(f"{d}/metrics.json")), json.load(open(f"{d}/args.json"))
            if stage == "1_organise" and len(glob.glob(f"{root}/{name}/2_polish/s*")) and not os.path.exists(d.replace("1_organise", "2_polish")):
                continue  # keep only the continued seed
            rows.append(f"{name}\t{stage}\t{d.rsplit('s', 1)[1]}\t{a['method']}\t{a['lam'] if a['method'] != 'none' else 0}\t{a['lr']}\t{a['steps']}\t{a['sparsity']}"
                        f"\t{r['image_mse']:.6f}\t{r['symmetry']:.4f}\t{r['early_symmetry']:.4f}\t{r['edges']}")
open(f"{out}/cat_stages.tsv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
