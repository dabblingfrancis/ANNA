#!/bin/bash
# Result 3: grokking with the paper's code. Needs: git clone https://github.com/fl97inc/are-ufos-real third_party/are-ufos-real
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/grok}
G="python grok/tc_grok.py"
for s in 1 2 3 4 5 6 7 8; do
  $G --method baseline --seed $s --out $OUT/wd0.03 &
  $G --method ufo --modality attention --seed $s --out $OUT/wd0.03 &
  $G --method ufo --modality mlp --seed $s --out $OUT/wd0.03 &
  $G --method tc --seed $s --out $OUT/wd0.03 &
  $G --method ufo --modality attention --seed $s --wd 0 --max_steps 200000 --out $OUT/wd0 &
  $G --method tc --seed $s --wd 0 --max_steps 200000 --out $OUT/wd0 &
done
wait
python grok/summary.py $OUT
