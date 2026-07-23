#!/usr/bin/env bash
# Master attack pipeline: build attack tasks, build RIDR attack caches, run all methods on
# the attack tasks, aggregate the robustness table. (Attack data must already be generated.)
set -e
BENCH="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BENCH"
PY=/ssd/guorui/miniconda3/envs/detect/bin/python
ATTACKS="paraphrase polish"
TASKS="within_domain_arxiv,within_domain_xsum,within_domain_writing,within_domain_yelp_review"
GPUS="0,7,5,3,2,6,4,1"

for a in $ATTACKS; do
  echo "[master] build attack tasks: $a"
  $PY attacks/build_attack_tasks.py --attack $a --tasks "$TASKS"
done

for a in $ATTACKS; do
  echo "[master] build RIDR attack caches: $a"
  $PY attacks/build_ridr_attack_caches.py --attack $a --gpus "$GPUS" --min-mb 22000
done

echo "[master] run attack eval (all registered methods x tasks x attacks)"
$PY attacks/run_attack_eval.py --attacks paraphrase,polish --tasks "$TASKS" --gpus "$GPUS" --min-mb 22000

echo "[master] aggregate"
$PY attacks/aggregate_attacks.py --attacks paraphrase,polish --tasks "$TASKS"
echo "[MASTER_ATTACK_DONE]"
