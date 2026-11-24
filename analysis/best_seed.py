"""Print the seed (s<k> dir) with the highest node-map symmetry in a run dir."""
import glob, json, sys
runs = {int(d.rsplit("/s", 1)[1]): json.load(open(f"{d}/metrics.json")) for d in glob.glob(f"{sys.argv[1]}/s*")}
print(max(runs, key=lambda s: runs[s]["symmetry"]))
