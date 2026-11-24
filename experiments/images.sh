#!/bin/bash
# Result 1: one TC setting on every image (variance floor off on the apple) vs the paper's UFO vs no regulariser, seeds 16-31 (apple 16-79).
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/images}
for img in butterfly skull cat apple; do
  floor=0.06; [ $img = apple ] && floor=0
  seedsets="16,17,18,19,20,21,22,23 24,25,26,27,28,29,30,31"
  [ $img = apple ] && seedsets="$seedsets $(for b in 32 40 48 56 64 72; do seq -s, $b $((b + 7)); done)"  # apple colour is noisy: 64 seeds
  for seeds in $seedsets; do
    python tc/train.py --target $img --seeds $seeds --method tc --lam 3 --k_first 128 --k_last 5 --floor $floor --out $OUT/$img/tc &
    python tc/train.py --target $img --seeds $seeds --method ufo --lam 0.3 --out $OUT/$img/ufo &
    python tc/train.py --target $img --seeds $seeds --method none --out $OUT/$img/none &
  done
done
wait
python analysis/images.py $OUT
