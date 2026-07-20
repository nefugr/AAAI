#!/usr/bin/env python
"""Ablation: RIDR rewriter / observer model choice (in-domain, arxiv subsample).

RIDR's signal comes from the rewrite-induced dynamics of a frozen observer LLM. This ablates
which model plays the rewriter vs the observer. Runs the real RIDR pipeline (fresh caches per
config) on a small arxiv subsample; reports in-domain test AUROC.

Usage: python analysis/exp_ablation_models.py --gpus 0,2,7  [--run]
"""
import os, sys, json, argparse, subprocess, threading, tempfile
import numpy as np
from sklearn.metrics import roc_auc_score
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
METHOD=f"{BENCH}/methods/ridr/structural_self_detector.py"
PY=sys.executable
TASK=f"{HERE}/subsample/arxiv_sub"
OUT=f"{HERE}/ablation_models"; os.makedirs(OUT, exist_ok=True)
MS="/ssd/guorui/.cache/modelscope/hub/models"
L3=f"{MS}/LLM-Research/Meta-Llama-3-8B-Instruct"
L31=f"{MS}/LLM-Research/Meta-Llama-3___1-8B-Instruct"
QWEN=f"{MS}/Qwen/Qwen2___5-7B-Instruct"
FAL_I="tiiuae/falcon-7b-instruct"; FAL="tiiuae/falcon-7b"

# (name, rewriter, observer)
CONFIGS=[
    ("baseline: Llama3 / Llama3",        L3,    L3),
    ("rewriter=Llama3.1",                L31,   L3),
    ("rewriter=Falcon-inst",             FAL_I, L3),
    ("observer=Llama3.1",                L3,    L31),
    ("observer=Falcon",                  L3,    FAL),
    ("observer=Qwen2.5-7B",              L3,    QWEN),
]

def run_one(name, rew, obs, gpu):
    tag=name.split(":")[0].replace(" ","_").replace("=","").replace("/","")
    od=f"{OUT}/{tag}"; os.makedirs(od, exist_ok=True)
    tsp=f"{od}/test.npz"
    if os.path.exists(tsp): return tag
    cache=tempfile.mkdtemp(prefix=f"abl_{tag}_")
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd=[PY, METHOD, "--train_file", f"{TASK}/train.jsonl", "--test_file", f"{TASK}/test.jsonl",
         "--rewrite_model", rew, "--observer_model", obs, "--cache_dir", cache,
         "--model_name", f"abl_{tag}.pt", "--seed", "42",
         "--encoder_type","cnn","--d_model","96","--response_dim","128","--seda_dim","96",
         "--batch_size","128","--max_samples","-1","--train_steps","120","--lr","1e-4",
         "--weight_decay","1e-3","--lambda_fisher","0.1","--save_scores", tsp]
    with open(f"{od}/run.log","w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=f"{BENCH}/methods/ridr")
    subprocess.run(["rm","-rf",cache])
    return tag

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,2,7")
    ap.add_argument("--run", action="store_true")
    args=ap.parse_args()
    if args.run:
        gpus=[int(g) for g in args.gpus.split(",")]
        lock=threading.Lock(); q=list(enumerate(CONFIGS)); done=[0]
        def worker(gpu):
            while True:
                with lock:
                    if not q: return
                    i,(name,rew,obs)=q.pop(0)
                run_one(name,rew,obs,gpu)
                with lock: done[0]+=1; print(f"[{done[0]}/{len(CONFIGS)}] {name} (gpu{gpu})",flush=True)
        ths=[threading.Thread(target=worker,args=(g,)) for g in gpus]
        [t.start() for t in ths]; [t.join() for t in ths]
    # report
    out=["# Ablation: rewriter / observer model (in-domain arxiv subsample, AUROC x100)\n",
         "RIDR pipeline re-run per config on a 250-train / 200-test arxiv subsample.\n",
         "| Config | Rewriter | Observer | AUROC |","|---|---|---|---|"]
    for name,rew,obs in CONFIGS:
        tag=name.split(":")[0].replace(" ","_").replace("=","").replace("/","")
        p=f"{OUT}/{tag}/test.npz"
        if os.path.exists(p):
            d=np.load(p); a=roc_auc_score(d["labels"], d["scores"])
        else: a=None
        rn=os.path.basename(rew).replace("Meta-","").replace("___","."); on=os.path.basename(obs).replace("Meta-","").replace("___",".")
        out.append(f"| {name} | {rn} | {on} | {a*100:.1f} |" if a is not None else f"| {name} | {rn} | {on} | (pending) |")
    txt="\n".join(out)+"\n"; open(f"{BENCH}/results/tables/EXP_ablation_models.md","w").write(txt); print(txt)

if __name__=="__main__":
    main()
