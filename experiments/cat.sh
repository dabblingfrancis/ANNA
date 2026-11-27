#!/bin/bash
# Result 2: the showcase cats, ANNA and UFO, three stages each: organise (8 seeds; continue the most symmetric), polish twice (lower strength, LR decay).
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/cat}
T="python anna/train.py --target cat"
pipeline() {  # $1 method, $2 organise strength, $3 polish strengths "a b"
  local d=$OUT/$1 l1=${3% *} l2=${3#* }
  $T --method $1 --lam $2 --seeds 0,1,2,3,4,5,6,7 --out $d/1_organise
  local s=$(python analysis/best_seed.py $d/1_organise)
  $T --method $1 --lam $l1 --seeds $s --decay 0.6 --resume $d/1_organise/s$s --out $d/2_polish
  $T --method $1 --lam $l2 --seeds $s --decay 0.6 --resume $d/2_polish/s$s --out $d/3_polish
}
[[ " ${*:-anna ufo} " == *" anna "* ]] && pipeline anna 0.3 "0.05 0.02" &
[[ " ${*:-anna ufo} " == *" ufo "* ]] && pipeline ufo 0.1 "0.05 0.02" &
wait
python analysis/cat.py $OUT
