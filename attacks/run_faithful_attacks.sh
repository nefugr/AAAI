cd /ssd/guorui/AAAI/detection_benchmark
BASE=/ssd/guorui/miniconda3/bin/python       # base env: has textattack
DET=/ssd/guorui/miniconda3/envs/detect/bin/python
T="within_domain_arxiv,within_domain_xsum,within_domain_writing,within_domain_yelp_review"
G="0,7,5,3,2,6,4,1"
# 1. generate (base env)
for a in character word back_translation; do
  $BASE attacks/attack_textattack.py --attack $a --all --part test
done
# 2. tasks + RIDR caches (detect env)
for a in character word back_translation; do
  $DET attacks/build_attack_tasks.py --attack $a --tasks "$T"
  $DET attacks/build_ridr_attack_caches.py --attack $a --gpus $G --min-mb 22000
done
# 3. eval (all 5 attacks, idempotent) + aggregate
ALL="paraphrase,polish,character,word,back_translation"
$DET attacks/run_attack_eval.py --attacks $ALL --tasks "$T" --gpus $G --min-mb 22000
$DET attacks/aggregate_attacks.py --attacks $ALL --tasks "$T"
echo FAITHFUL_ATTACKS_DONE
