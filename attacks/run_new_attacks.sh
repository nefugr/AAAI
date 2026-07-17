cd /ssd/guorui/AAAI/detection_benchmark
PY=/ssd/guorui/miniconda3/envs/detect/bin/python
T="within_domain_arxiv,within_domain_xsum,within_domain_writing,within_domain_yelp_review"
G="0,7,5,3,2,6,4,1"
# 1. generate
$PY attacks/attack_perturbation.py --all --part test --rate 0.12
$PY attacks/attack_gpt.py --all --attack back_translation --part test --workers 20
# 2. tasks + RIDR caches
for a in perturbation back_translation; do
  $PY attacks/build_attack_tasks.py --attack $a --tasks "$T"
  $PY attacks/build_ridr_attack_caches.py --attack $a --gpus $G --min-mb 22000
done
# 3. eval (all 4 attacks, idempotent) + aggregate
$PY attacks/run_attack_eval.py --attacks paraphrase,polish,perturbation,back_translation --tasks "$T" --gpus $G --min-mb 22000
$PY attacks/aggregate_attacks.py --attacks paraphrase,polish,perturbation,back_translation --tasks "$T"
echo NEW_ATTACKS_DONE
