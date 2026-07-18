#!/usr/bin/env bash
# Prepare the adversarial-training augmentation data used by the attack evaluation.
#
# The attack protocol trains every detector with a small fraction of surface-perturbed
# (character) pairs mixed into the TRAIN split. This script produces those pairs and their
# RIDR structural caches, once. It is idempotent; re-running skips finished splits.
#
#   data/attacks/character/<split>/train.jsonl        (committed; CharSwap on the AI side)
#   data/caches_attack/character/<split>/train.npz    (regenerable; RIDR dynamics on GPU)
#
# Usage: bash attacks/build_adv_train.sh [PAIRS_PER_SPLIT] [GPUS]
set -e
cd "$(dirname "$0")/.."
PAIRS="${1:-56}"                       # ~10% of the 560-pair train split
GPUS="${2:-0,1,2,3,4,5,6,7}"
BASE=/ssd/guorui/miniconda3/bin/python                          # base env has textattack
DET=/ssd/guorui/miniconda3/envs/detect/bin/python

echo "[adv-train] 1/2  generating character-perturbed TRAIN pairs (${PAIRS}/split)"
for s in $(ls data/splits); do
  $BASE attacks/attack_textattack.py --attack character --splits "$s" --part train --limit "$PAIRS" &
done
wait

echo "[adv-train] 2/2  building RIDR structural caches for the perturbed train pairs"
$DET attacks/build_ridr_attack_caches.py --attack character --part train --gpus "$GPUS" --min-mb 40000

echo "[adv-train] done -> data/attacks/character/*/train.jsonl + data/caches_attack/character/*/train.npz"
