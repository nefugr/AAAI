#!/usr/bin/env python
"""Cross-lingual experiment: train on Chinese, test on English (zh -> en).

Detectors are trained on a Chinese 百科 corpus (analysis/crosslingual/zh_train.jsonl, built by
build_chinese_data.py with the benchmark's construction recipe) and evaluated on each English
within_domain test set subsampled into the SAME folder (en_test_<dom>.jsonl, 100 pairs/domain).
This probes whether a detector's signal is language-transferable.

Methods: RIDR, RepreGuard (frozen-observer + task-only training), L2R (external rewriter),
Fast-DetectGPT (zero-shot; no training stage, shown as a language-agnostic reference).

Uniform metrics via core/metrics.compute: threshold for F1 is chosen on the Chinese TRAIN scores
only (never on English test), so F1 measures whether the Chinese-calibrated operating point
transfers. AUROC / TPR@5%FPR are threshold-free. Per-domain then averaged over the 4 domains.

Stages (each writes score jsonl under analysis/crosslingual/out/<method>/zh2en_<dom>/):
  --stage ridr --gpu G          RIDR direct (3-seed ensemble, shared zh cache)
  --stage repreguard --gpus G,G RepreGuard run.py per domain
  --stage fastdetect --gpu G    Fast-DetectGPT scores zh_train + en_test texts
  --stage l2r                   merge L2R zh rewrite shards, then run.py per domain
  --report                      aggregate all -> results/tables/EXP_crosslingual.md
"""
import os, sys, json, argparse, subprocess, glob, threading, hashlib
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
sys.path.insert(0, f"{BENCH}/core")
from metrics import compute
PY=sys.executable
CL=f"{HERE}/crosslingual"
OUT=f"{CL}/out"
TASKS=f"{CL}/tasks"
DOMS=["arxiv","xsum","writing","yelp_review"]
RIDR=f"{BENCH}/methods/ridr/structural_self_detector.py"
L3="/ssd/guorui/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"
SEEDS=[42,123,456]
METHODS=[("ridr","RIDR",False),("repreguard","RepreGuard",False),("roberta","RoBERTa",False),
         ("l2r","L2R",True),("fast_detect_gpt","Fast-DetectGPT",False)]

def emit(scores, labels, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path,"w") as f:
        for s,l in zip(scores,labels): f.write(json.dumps({"score":float(s),"label":int(l)})+"\n")

# ---------------- RIDR (direct; shared Chinese train cache) ----------------
def run_ridr(gpu):
    cache=f"{CL}/_ridr_cache"; os.makedirs(cache, exist_ok=True)
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1",
             TRANSFORMERS_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    for dom in DOMS:
        od=f"{OUT}/ridr/zh2en_{dom}"; os.makedirs(od, exist_ok=True)
        if os.path.exists(f"{od}/test_scores.jsonl"): print(f"[ridr] {dom} cached",flush=True); continue
        te_all, tr_all = [], []
        for sd in SEEDS:
            tsp=f"{od}/test_s{sd}.npz"; trp=f"{od}/train_s{sd}.npz"
            if not (os.path.exists(tsp) and os.path.exists(trp)):
                cmd=[PY, RIDR,
                     "--train_file", f"{CL}/zh_train.jsonl",           # base 'zh_train' -> shared cache
                     "--test_file",  f"{CL}/en_test_{dom}.jsonl",      # unique base -> own cache
                     "--rewrite_model", L3, "--observer_model", L3, "--cache_dir", cache,
                     "--model_name", f"cl_{dom}_s{sd}.pt", "--seed", str(sd),
                     "--encoder_type","cnn","--d_model","96","--response_dim","128","--seda_dim","96",
                     "--batch_size","128","--max_samples","-1","--train_steps","120","--lr","1e-4",
                     "--weight_decay","1e-3","--lambda_fisher","0.1",
                     "--save_scores", tsp, "--save_train_scores", trp]
                with open(f"{od}/run_s{sd}.log","w") as f:
                    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=os.path.dirname(RIDR))
                for p in glob.glob(f"{cache}/cl_{dom}_s{sd}.pt"): os.remove(p)
            te_all.append(np.load(tsp)); tr_all.append(np.load(trp))
        emit(np.mean([d["scores"] for d in te_all],axis=0), te_all[0]["labels"], f"{od}/test_scores.jsonl")
        emit(np.mean([d["scores"] for d in tr_all],axis=0), tr_all[0]["labels"], f"{od}/train_scores.jsonl")
        print(f"[ridr] {dom} done",flush=True)

# ---------------- RepreGuard (run.py per domain) ----------------
def run_repreguard(gpus):
    gl=[g.strip() for g in gpus.split(",")]
    lock=threading.Lock(); q=list(DOMS)
    def worker(gpu):
        while True:
            with lock:
                if not q: return
                dom=q.pop(0)
            od=f"{OUT}/repreguard/zh2en_{dom}"
            if os.path.exists(f"{od}/test_scores.jsonl"): print(f"[rg] {dom} cached",flush=True); continue
            subprocess.run([PY, f"{BENCH}/methods/repreguard/run.py",
                "--task-dir", f"{TASKS}/zh2en_{dom}", "--out-dir", od, "--gpu", gpu])
            print(f"[rg] {dom} done (gpu{gpu})",flush=True)
    ths=[threading.Thread(target=worker,args=(g,)) for g in gl]
    [t.start() for t in ths]; [t.join() for t in ths]

# ---------------- RoBERTa (per-task run.py; roberta-base fine-tune) ----------------
def run_roberta(gpus):
    gl=[g.strip() for g in gpus.split(",")]
    lock=threading.Lock(); q=list(DOMS)
    def worker(gpu):
        while True:
            with lock:
                if not q: return
                dom=q.pop(0)
            od=f"{OUT}/roberta/zh2en_{dom}"
            if os.path.exists(f"{od}/test_scores.jsonl"): print(f"[rob] {dom} cached",flush=True); continue
            subprocess.run([PY, f"{BENCH}/methods/roberta/run.py",
                "--task-dir", f"{TASKS}/zh2en_{dom}", "--out-dir", od, "--gpu", gpu])
            print(f"[rob] {dom} done (gpu{gpu})",flush=True)
    ths=[threading.Thread(target=worker,args=(g,)) for g in gl]
    [t.start() for t in ths]; [t.join() for t in ths]

# ---------------- L2R (merge zh rewrite shards, then run.py) ----------------
def run_l2r():
    rewdir=f"{BENCH}/results/raw_scores/l2r/_rewrites"
    merged=f"{BENCH}/results/raw_scores/l2r/_rewrites.jsonl"
    have=set()
    if os.path.exists(merged):
        for l in open(merged):
            try: have.add(json.loads(l)["h"])
            except: pass
    n=0
    with open(merged,"a") as out:
        for sh in sorted(glob.glob(f"{rewdir}/shard_*.jsonl")):
            for l in open(sh):
                try: o=json.loads(l)
                except: continue
                if o["h"] in have: continue
                have.add(o["h"]); out.write(json.dumps(o,ensure_ascii=False)+"\n"); n+=1
    print(f"[l2r] merged {n} new zh rewrites into _rewrites.jsonl",flush=True)
    for dom in DOMS:
        od=f"{OUT}/l2r/zh2en_{dom}"
        subprocess.run([PY, f"{BENCH}/methods/l2r/run.py",
            "--task-dir", f"{TASKS}/zh2en_{dom}", "--out-dir", od])
        print(f"[l2r] {dom} done",flush=True)

# ---------------- Fast-DetectGPT (zero-shot; score zh_train + en_test) ----------------
def run_fastdetect(gpu):
    os.environ["CUDA_VISIBLE_DEVICES"]=str(gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
    sys.path.insert(0, f"{BENCH}/methods/fast_detect_gpt")
    localcache=f"{OUT}/fast_detect_gpt/_text_scores.jsonl"
    os.makedirs(os.path.dirname(localcache), exist_ok=True)
    cache={}
    # seed from the global benchmark cache (English texts already scored there)
    gcache=f"{BENCH}/results/raw_scores/fast_detect_gpt/_text_scores.jsonl"
    for p in [gcache, localcache]:
        if os.path.exists(p):
            for l in open(p):
                try: d=json.loads(l); cache[d["text"]]=d["score"]
                except: pass
    # gather needed texts
    need={}
    def add(path):
        for l in open(path):
            r=json.loads(l)
            for k in ("original","rewritten"):
                if r.get(k): need[r[k]]=None
    add(f"{CL}/zh_train.jsonl")
    for dom in DOMS: add(f"{CL}/en_test_{dom}.jsonl")
    todo=[t for t in need if t not in cache]
    print(f"[fast] {len(need)} texts, {len(todo)} to score",flush=True)
    if todo:
        from fast_detect_gpt_detector import FastDetectGPTDetector
        det=FastDetectGPTDetector(analytic=True, max_length=0)
        with open(localcache,"a") as cf:
            for i,t in enumerate(todo):
                try: s=float(det.compute_score(t)["ai_score"])
                except Exception: s=float("nan")
                cache[t]=s; cf.write(json.dumps({"text":t,"score":s},ensure_ascii=False)+"\n")
                if (i+1)%200==0: cf.flush(); print(f"  {i+1}/{len(todo)}",flush=True)
    # emit train (zh) + test (en) per domain
    def rows_for(path):
        sc,lb=[],[]
        for l in open(path):
            r=json.loads(l)
            for k,lab in (("original",0),("rewritten",1)):
                if r.get(k) and r[k] in cache:
                    sc.append(cache[r[k]]); lb.append(lab)
        return np.array(sc,float), np.array(lb,int)
    tr_s,tr_l=rows_for(f"{CL}/zh_train.jsonl")
    for dom in DOMS:
        te_s,te_l=rows_for(f"{CL}/en_test_{dom}.jsonl")
        od=f"{OUT}/fast_detect_gpt/zh2en_{dom}"
        emit(tr_s,tr_l,f"{od}/train_scores.jsonl"); emit(te_s,te_l,f"{od}/test_scores.jsonl")
    print("[fast] done",flush=True)

# ---------------- report ----------------
def load(path):
    r=[json.loads(l) for l in open(path)]
    return np.array([x["score"] for x in r],float), np.array([x["label"] for x in r],int)

def report():
    res={}   # method -> metric -> [per-domain]
    for mk,_,_ in METHODS:
        res[mk]={"auc":[],"tpr5":[],"f1":[]}
        for dom in DOMS:
            base=f"{OUT}/{mk}/zh2en_{dom}"
            tp,tep=f"{base}/train_scores.jsonl", f"{base}/test_scores.jsonl"
            if not (os.path.exists(tp) and os.path.exists(tep)):
                for k in res[mk]: res[mk][k].append(None);
                continue
            trs,trl=load(tp); tes,tel=load(tep)
            ok=np.isfinite(tes); tes2,tel2=tes[ok],tel[ok]
            oktr=np.isfinite(trs); m=compute(trs[oktr],trl[oktr],tes2,tel2)
            res[mk]["auc"].append(m["auc"]); res[mk]["tpr5"].append(m["tpr5"]); res[mk]["f1"].append(m["f1_train_bestf1"])
    def avg(v):
        xs=[x for x in v if x is not None]; return float(np.mean(xs)) if xs else None
    out=["# Cross-lingual experiment: Chinese-train -> English-test (AUROC / TPR@5%FPR / F1 x100)\n",
         "Detectors trained on a Chinese 百科 corpus (600 pairs, built with the benchmark's "
         "construction recipe) and evaluated on each English within_domain test set (100 pairs/domain, "
         "subsampled into the same folder). F1 threshold is fixed on the Chinese train scores only. "
         "Per-domain then averaged over the 4 English domains. "
         "Fast-DetectGPT is zero-shot (no training stage) — a language-agnostic reference.\n",
         "| Method | "+" | ".join(f"AUROC-{d}" for d in DOMS)+" | AUROC | TPR@5% | F1 |",
         "|"+"---|"*(len(DOMS)+4)]
    for mk,name,ext in METHODS:
        tag=""
        per=[f"{v*100:.1f}" if v is not None else "--" for v in res[mk]["auc"]]
        a,t,f1=avg(res[mk]["auc"]),avg(res[mk]["tpr5"]),avg(res[mk]["f1"])
        cell=lambda v: f"{v*100:.1f}" if v is not None else "--"
        out.append(f"| {name}{tag} | "+" | ".join(per)+f" | {cell(a)} | {cell(t)} | {cell(f1)} |")
    txt="\n".join(out)+"\n"
    open(f"{BENCH}/results/tables/EXP_crosslingual.md","w").write(txt); print(txt)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ridr","repreguard","roberta","fastdetect","l2r"])
    ap.add_argument("--gpu", default="7"); ap.add_argument("--gpus", default="6,7")
    ap.add_argument("--report", action="store_true")
    args=ap.parse_args()
    if args.stage=="ridr": run_ridr(args.gpu)
    elif args.stage=="repreguard": run_repreguard(args.gpus)
    elif args.stage=="roberta": run_roberta(args.gpus)
    elif args.stage=="fastdetect": run_fastdetect(args.gpu)
    elif args.stage=="l2r": run_l2r()
    if args.report: report()

if __name__=="__main__":
    main()
