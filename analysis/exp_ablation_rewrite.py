#!/usr/bin/env python
"""Ablation (secondary): RIDR rewrite temperature / sampling strategy (in-domain arxiv subsample).

RIDR's dynamics field is induced by ONE rewrite of the input. This ablates how the rewrite is
sampled: greedy (deterministic) vs nucleus sampling at T=0.7 / T=1.0. Runs the real RIDR
pipeline (fresh caches per config, since the rewrite text changes) on the arxiv subsample and
reports in-domain test AUROC. Complements exp_ablation_models.py (which fixes greedy and varies
the model). Observer = rewriter = Llama-3-8B-Instruct throughout.

Usage: python analysis/exp_ablation_rewrite.py --gpus 1,3,4  [--run]
"""
import os, sys, json, argparse, subprocess, threading, tempfile
import numpy as np
from sklearn.metrics import roc_auc_score
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
METHOD=f"{BENCH}/methods/ridr/structural_self_detector.py"
PY=sys.executable
TASK=f"{HERE}/subsample/arxiv_sub"
OUT=f"{HERE}/ablation_rewrite"; os.makedirs(OUT, exist_ok=True)
L3="/ssd/guorui/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"

# (name, do_sample, temperature)
CONFIGS=[
    ("greedy (default)", False, 0.8),
    ("sample T=0.7",     True,  0.7),
    ("sample T=1.0",     True,  1.0),
]

def run_one(name, do_sample, temp, gpu):
    tag=name.split(" ")[0]+("" if not do_sample else f"_T{temp}")
    tag=tag.replace("=","").replace(".","p")
    od=f"{OUT}/{tag}"; os.makedirs(od, exist_ok=True)
    tsp=f"{od}/test.npz"
    if os.path.exists(tsp): return tag
    cache=tempfile.mkdtemp(prefix=f"ablr_{tag}_")
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd=[PY, METHOD, "--train_file", f"{TASK}/train.jsonl", "--test_file", f"{TASK}/test.jsonl",
         "--rewrite_model", L3, "--observer_model", L3, "--cache_dir", cache,
         "--model_name", f"ablr_{tag}.pt", "--seed", "42",
         "--encoder_type","cnn","--d_model","96","--response_dim","128","--seda_dim","96",
         "--batch_size","128","--max_samples","-1","--train_steps","120","--lr","1e-4",
         "--weight_decay","1e-3","--lambda_fisher","0.1","--save_scores", tsp]
    if do_sample: cmd += ["--rewrite_do_sample","--rewrite_temperature",str(temp),"--rewrite_top_p","0.95"]
    with open(f"{od}/run.log","w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=f"{BENCH}/methods/ridr")
    subprocess.run(["rm","-rf",cache])
    return tag

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpus", default="1,3,4")
    ap.add_argument("--run", action="store_true")
    args=ap.parse_args()
    if args.run:
        gpus=[g.strip() for g in args.gpus.split(",")]
        lock=threading.Lock(); q=list(CONFIGS); done=[0]
        def worker(gpu):
            while True:
                with lock:
                    if not q: return
                    name,ds,tp=q.pop(0)
                run_one(name,ds,tp,gpu)
                with lock: done[0]+=1; print(f"[{done[0]}/{len(CONFIGS)}] {name} (gpu{gpu})",flush=True)
        ths=[threading.Thread(target=worker,args=(g,)) for g in gpus]
        [t.start() for t in ths]; [t.join() for t in ths]
    out=["# Ablation: rewrite temperature / sampling (in-domain arxiv subsample, AUROC x100)\n",
         "RIDR pipeline re-run per config on a 250-train / 200-test arxiv subsample; only the "
         "rewrite-sampling strategy changes (observer = rewriter = Llama-3-8B-Instruct).\n",
         "| Rewrite sampling | AUROC |","|---|---|"]
    for name,ds,tp in CONFIGS:
        tag=name.split(" ")[0]+("" if not ds else f"_T{tp}"); tag=tag.replace("=","").replace(".","p")
        p=f"{OUT}/{tag}/test.npz"
        a=roc_auc_score(*(lambda d:(d["labels"],d["scores"]))(np.load(p))) if os.path.exists(p) else None
        out.append(f"| {name} | {a*100:.1f} |" if a is not None else f"| {name} | (pending) |")
    txt="\n".join(out)+"\n"; open(f"{BENCH}/results/tables/EXP_ablation_rewrite.md","w").write(txt); print(txt)

if __name__=="__main__":
    main()
