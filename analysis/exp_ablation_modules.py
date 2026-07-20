#!/usr/bin/env python
"""Component ablation: which RIDR module carries the signal (in-domain, macro over 4 domains).

RIDR = rewrite-induced token-layer dynamics field [T,L,2] (ch0 depth=cross-layer, ch1 time=
cross-token) -> StructuralDifferenceMatcher (soft-align original vs rewrite + residual) ->
SeparablePooling -> SEDA closed-form Fisher/LDA head, trained with BCE + bounded-Fisher.

Every config REUSES the main experiment's frozen faithful@1024 cache (data/caches/splits/),
recomposed per task exactly like methods/ridr/run.py -- so `Full RIDR` here IS the main-benchmark
model (single seed vs its 3-seed ensemble). No re-rewriting. Channel ablations slice the cached
[.,.,2] field; disable_rewrite uses only X_orig -- both reuse the same faithful cache.

Setting: in-domain, run on each of the 4 within_domain tasks, then AUROC/TPR averaged over the
4 domains (same macro convention as the main table -- avoids reading one saturated domain).
Metrics: AUROC and TPR@5%FPR, x100. Single seed 42.

Configs (each removes/alters exactly one component vs Full):
  full         Full RIDR (cnn encoder, dual-stream, both channels, soft-align, SEDA, Fisher)
  no_rewrite   drop the rewrite anchor -> single stream (original dynamics only)
  depth_only   keep only the cross-layer channel
  time_only    keep only the cross-token channel
  hard_align   hard positional alignment instead of soft cross-attention
  enc_none     no grid encoder

Usage: python analysis/exp_ablation_modules.py --run --gpus 2,3,4,5,6,7
"""
import os, sys, argparse, subprocess, threading
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
sys.path.insert(0, f"{BENCH}/methods/ridr")
from run import recompose_cache
METHOD=f"{BENCH}/methods/ridr/structural_self_detector.py"
PY=sys.executable
L3="/ssd/guorui/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"
OUT=f"{HERE}/ablation_modules"

DOMAINS=["arxiv","xsum","writing","yelp_review"]
TASKS=[f"within_domain_{d}" for d in DOMAINS]

BASE=["--encoder_type","cnn","--d_model","96","--response_dim","128","--seda_dim","96",
      "--batch_size","128","--max_samples","-1","--train_steps","120","--lr","1e-4",
      "--weight_decay","1e-3","--lambda_fisher","0.1"]

CONFIGS=[
    ("full",        "Full RIDR",                          []),
    ("no_rewrite",  "w/o rewrite anchor (single-stream)", ["--disable_rewrite"]),
    ("depth_only",  "depth channel only",                 ["--channels","depth"]),
    ("time_only",   "time channel only",                  ["--channels","time"]),
    ("hard_align",  "w/o soft alignment (hard)",          ["--disable_cross_attention"]),
    ("enc_none",    "w/o grid encoder",                   ["--encoder_type","none"]),
]

def tpr_at_fpr(y, s, f=0.05):
    if len(np.unique(y)) < 2: return 0.0
    fpr, tpr, _ = roc_curve(y, s); ok = np.where(fpr <= f)[0]
    return float(tpr[ok].max()) if len(ok) else 0.0

def run_one(task, cache, tag, extra, gpu):
    od=f"{OUT}/{task}/{tag}"; os.makedirs(od, exist_ok=True)
    if os.path.exists(f"{od}/test.npz"): return
    jd=f"{BENCH}/data/composed/{task}"
    cmd=[PY, METHOD, "--train_file", f"{jd}/train.jsonl", "--test_file", f"{jd}/test.jsonl",
         "--rewrite_model", L3, "--observer_model", L3, "--cache_dir", cache,
         "--model_name", f"mod_{tag}.pt", "--seed", "42", "--save_scores", f"{od}/test.npz"]
    ekeys={e for e in extra if e.startswith("--")}
    i=0
    while i < len(BASE):
        f=BASE[i]
        if f in ("--encoder_type","--lambda_fisher") and f in ekeys: i+=2; continue
        cmd.append(f); i+=1
    cmd+=extra
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with open(f"{od}/run.log","w") as fp:
        subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, env=env, cwd=f"{BENCH}/methods/ridr")

def report():
    # per config: mean over domains of AUROC and TPR
    full=None; rows=[]
    for tag,pretty,_ in CONFIGS:
        aus,tps=[],[]
        for task in TASKS:
            p=f"{OUT}/{task}/{tag}/test.npz"
            if os.path.exists(p):
                d=np.load(p); aus.append(roc_auc_score(d["labels"],d["scores"])); tps.append(tpr_at_fpr(d["labels"],d["scores"]))
        a=float(np.mean(aus)) if aus else None
        t=float(np.mean(tps)) if tps else None
        if tag=="full": full=(a,t)
        rows.append((pretty,a,t))
    out=["# Component ablation: RIDR modules (in-domain, macro over 4 domains, x100)\n",
         "Every config reuses the main experiment's frozen faithful@1024 cache (recomposed per "
         "domain), so **Full RIDR here is the main-benchmark model** (single seed vs its 3-seed "
         "ensemble). AUROC / TPR@5%FPR averaged over the 4 within-domain tasks (arxiv, xsum, "
         "writing, yelp_review). Each row removes/alters exactly one component; Δ = change vs Full.\n",
         "| Component | AUROC | Δ | TPR@5%FPR | Δ |","|---|---|---|---|---|"]
    def dd(v,fv): return "" if (v is None or fv is None or abs(v-fv)<1e-9) else f"{(v-fv)*100:+.1f}"
    for pretty,a,t in rows:
        if a is None: out.append(f"| {pretty} | (pending) | | | |"); continue
        out.append(f"| {pretty} | {a*100:.1f} | {dd(a,full[0])} | {t*100:.1f} | {dd(t,full[1])} |")
    txt="\n".join(out)+"\n"
    open(f"{BENCH}/results/tables/EXP_ablation_modules.md","w").write(txt); print(txt)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpus", default="2,3,4,5,6,7")
    ap.add_argument("--run", action="store_true")
    args=ap.parse_args()
    if args.run:
        gpus=[g.strip() for g in args.gpus.split(",")]
        # job queue = (task, config) pairs; recompose each domain's cache lazily under a lock
        caches={}; clock=threading.Lock()
        def get_cache(task):
            with clock:
                if task in caches: return caches[task]
                c=f"{OUT}/{task}/_faithful_cache"; os.makedirs(c, exist_ok=True)
                if not (os.path.exists(f"{c}/train.npz") and os.path.exists(f"{c}/test.npz")):
                    print(f"[{task}] recomposing faithful cache ...",flush=True)
                    recompose_cache(task, c)
                caches[task]=c; return c
        jobs=[(task,cfg) for task in TASKS for cfg in CONFIGS]
        lock=threading.Lock(); q=list(jobs); done=[0]
        def worker(gpu):
            while True:
                with lock:
                    if not q: return
                    task,(tag,pretty,extra)=q.pop(0)
                cache=get_cache(task)
                run_one(task, cache, tag, extra, gpu)
                with lock: done[0]+=1; print(f"[{done[0]}/{len(jobs)}] {task}/{tag} (gpu{gpu})",flush=True)
        ths=[threading.Thread(target=worker,args=(g,)) for g in gpus]
        [t.start() for t in ths]; [t.join() for t in ths]
    report()

if __name__=="__main__":
    main()
