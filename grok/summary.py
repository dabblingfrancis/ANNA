"""Result 3 tables from the run CSVs: steps to grok per run and per arm (median over all runs; a run that never grokked counts at its cap)."""
import csv, glob, os, re, sys
from collections import defaultdict
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "runs/grok"
out = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(out, exist_ok=True)
NAME = {"baseline": "weight decay only", "scheduled": "paper's UFO", "anna": "ANNA (strength 1)"}

runs = ["weight_decay\tarm\tmodality\tseed\tgrok_step\tstop_step"]
arms = defaultdict(list)
for f in sorted(glob.glob(f"{root}/**/*.csv", recursive=True)):
    r = list(csv.DictReader(open(f)))[-1]
    arm = "no regulariser" if r["treatment"] == "baseline" and float(r["weight_decay"]) == 0 else NAME[r["treatment"]]
    mod = "" if r["treatment"] == "baseline" else r["modality"]
    if r["treatment"] == "anna":
        k = re.search(r"k(\d+)to(\d+)", os.path.basename(f))
        mod += f" (top-k {k[1]}->{k[2]})"
    g = int(float(r["grok_step"])) if r["grok_step"] not in ("", "None") else None
    runs.append(f"{r['weight_decay']}\t{arm}\t{mod}\t{r['seed']}\t{g or ''}\t{r['stop_step']}")
    arms[r["weight_decay"], arm, mod].append((g or int(r["stop_step"]), g is not None))
S = ["weight_decay\tarm\tmodality\tseeds\tgrokked\tmedian_steps\tmin\tmax"]
for (wd, arm, mod), v in sorted(arms.items()):
    g = [t for t, e in v if e]
    S.append(f"{wd}\t{arm}\t{mod}\t{len(v)}\t{len(g)}\t{int(np.median([t for t, _ in v]))}\t{min(g)}\t{max(g)}")
open(f"{out}/grokking_runs.tsv", "w").write("\n".join(runs) + "\n")
open(f"{out}/grokking_summary.tsv", "w").write("\n".join(S) + "\n")
print("\n".join(S))
