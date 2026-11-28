#!/bin/bash
# Video: the cat during training, ANNA (the showcase recipe) vs no regulariser, from the same seed; also the unregularised
# reference for result 2. Snapshots -> frames in $OUT/video.
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/video}
T="python anna/train.py --target cat --snapshots 1"
$T --method anna --lam 0.3 --seeds 0,1,2,3,4,5,6,7 --out $OUT/anna/1_organise &
$T --method none --seeds 0,1,2,3,4,5,6,7 --out $OUT/none/1_organise &
wait
s=$(python analysis/best_seed.py $OUT/anna/1_organise)
$T --method anna --lam 0.05 --seeds $s --decay 0.6 --snap_offset 50000 --resume $OUT/anna/1_organise/s$s --out $OUT/anna/2_polish
$T --method anna --lam 0.02 --seeds $s --decay 0.6 --snap_offset 100000 --resume $OUT/anna/2_polish/s$s --out $OUT/anna/3_polish &
$T --method none --seeds $s --lr 3e-4 --decay 0.6 --steps 100000 --snap_offset 50000 --resume $OUT/none/1_organise/s$s --out $OUT/none/2_continue &
wait
python analysis/video.py $OUT/video anna:$OUT/anna/1_organise/s$s,$OUT/anna/2_polish/s$s,$OUT/anna/3_polish/s$s no_regulariser:$OUT/none/1_organise/s$s,$OUT/none/2_continue/s$s
