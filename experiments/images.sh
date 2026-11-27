#!/bin/bash
# Result 1: ANNA (strength 0.3, top-k 128->5) vs the paper's UFO vs no regulariser on three images, seeds 16-31.
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/images}
for img in butterfly skull cat; do
  for seeds in 16,17,18,19,20,21,22,23 24,25,26,27,28,29,30,31; do
    python anna/train.py --target $img --seeds $seeds --method anna --lam 0.3 --out $OUT/$img/anna &
    python anna/train.py --target $img --seeds $seeds --method ufo --lam 0.3 --out $OUT/$img/ufo &
    python anna/train.py --target $img --seeds $seeds --method none --out $OUT/$img/none &
  done
done
wait
python analysis/images.py $OUT
