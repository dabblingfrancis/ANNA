#!/bin/bash
# Result 2: the TC cat and the UFO cat, five stages each: organise (8 seeds; continue the most symmetric), polish x2, sparsify + prune, refine.
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/cat}
T="python tc/train.py --target cat"
pipeline() {  # $1 name, $2 method, $3 organise strength, $4 polish strengths "a b", $5 sparsity, $6 extra regulariser flags, $7 polish/sparsify lr
  local d=$OUT/$1 m=$2 l1=${4% *} l2=${4#* } lr="--lr $7"
  $T --method $m --lam $3 $6 --seeds 0,1,2,3,4,5,6,7 --out $d/1_organise
  local s=$(python analysis/best_seed.py $d/1_organise)
  $T --method $m --lam $l1 $6 --seeds $s $lr --decay 0.6 --resume $d/1_organise/s$s --out $d/2_polish
  $T --method $m --lam $l2 $6 --seeds $s $lr --decay 0.6 --resume $d/2_polish/s$s --out $d/3_polish
  $T --method $m --lam $l2 $6 --seeds $s $lr --sel 0.1,0.1,1 --steps 30000 --sparsity $5 --resume $d/3_polish/s$s --out $d/4_sparsify
  $T --method $m --lam $l2 $6 --seeds $s $lr --sel 0.1,0.1,1 --steps 5000 --sparsity $5 --sparsity_ramp 0,0 --prune 0.01 --resume $d/4_sparsify/s$s --out $d/4_prune
  $T --method none --seeds $s --steps 10000 --npix 0 --lr 1e-4 --decay 0.3 --prune 0.01 --resume $d/4_prune/s$s --out $d/5_refine
}
[[ " ${*:-tc ufo} " == *" tc "* ]] && pipeline tc tc 3 "1.5 0.6" 2e-5 "--k_first 128 --k_last 5" 1e-3 &
[[ " ${*:-tc ufo} " == *" ufo "* ]] && pipeline ufo ufo 0.1 "0.05 0.02" 1.1e-5 "" 3e-3 &
wait
python analysis/cat.py $OUT
