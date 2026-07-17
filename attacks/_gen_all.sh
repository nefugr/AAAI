cd /ssd/guorui/AAAI/detection_benchmark
PY=/ssd/guorui/miniconda3/envs/detect/bin/python
$PY attacks/attack_gpt.py --all --attack paraphrase --part test --workers 20
$PY attacks/attack_gpt.py --all --attack polish --part test --workers 20
echo GEN_ALL_DONE
