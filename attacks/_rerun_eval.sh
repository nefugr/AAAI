cd /ssd/guorui/AAAI/detection_benchmark
PY=/ssd/guorui/miniconda3/envs/detect/bin/python
T="within_domain_arxiv,within_domain_xsum,within_domain_writing,within_domain_yelp_review"
$PY attacks/run_attack_eval.py --attacks paraphrase,polish --tasks "$T" --gpus 0,7,5,3,2,6,4,1 --min-mb 22000
$PY attacks/aggregate_attacks.py --attacks paraphrase,polish --tasks "$T"
echo RERUN_EVAL_DONE
