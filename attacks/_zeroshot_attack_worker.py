#!/usr/bin/env python
"""Score a zero-shot detector on ONE attack task, in its own process (so CUDA_VISIBLE_DEVICES
is isolated). Reuses the clean train scores (identical texts) and scores the attacked test.
Args: <method> <attack> <task> <out_dir> <bench>
"""
import os, sys, json, shutil, importlib.util
for k in ["ALL_PROXY","all_proxy","HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy"]:
    os.environ.pop(k, None)
method, attack, task, out_dir, bench = sys.argv[1:6]
os.makedirs(out_dir, exist_ok=True)
ctr = f"{bench}/results/raw_scores/{method}/{task}/train_scores.jsonl"
if os.path.exists(ctr):
    shutil.copy(ctr, f"{out_dir}/train_scores.jsonl")
spec = importlib.util.spec_from_file_location("sa", f"{bench}/methods/zeroshot/score_all.py")
sa = importlib.util.module_from_spec(spec); spec.loader.exec_module(sa)
score = sa.load_detector(method)
rows = []
for l in open(f"{bench}/data/composed_attack/{attack}/{task}/test.jsonl"):
    o = json.loads(l)
    for field, label in [("original", 0), ("rewritten", 1)]:
        t = o.get(field)
        if t:
            try: s = float(score(t))
            except Exception: s = float("nan")
            rows.append({"score": s, "label": label})
with open(f"{out_dir}/test_scores.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("ZS_ATTACK_OK", out_dir)
