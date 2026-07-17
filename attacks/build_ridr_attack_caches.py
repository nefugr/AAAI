#!/usr/bin/env python
"""Build RIDR structural caches for ATTACKED split test sets, so RIDR can be evaluated on
attacked data. Uses the SAME faithful@1024 config as the clean caches (rewrite the text with
Llama-3-8B-Instruct, extract the 3D dynamics tensor). Output matches data/caches/splits/*
(5D X_rew). Per attacked split test.jsonl -> data/caches_attack/<attack>/<split>/test.npz.

Human text (`original`) is unchanged vs clean; only the AI text (`rewritten`) is attacked, so
the cache genuinely reflects the attacked distribution. GPU-pool over (attack, split) jobs.

Usage: python attacks/build_ridr_attack_caches.py --attack paraphrase [--gpus 0,7,...] [--splits ...]
"""
import os, sys, json, argparse, subprocess, time, threading, glob
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
RIDR=f"{BENCH}/methods/ridr"
sys.path.insert(0, RIDR)
L3="/ssd/guorui/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"
PY=sys.executable

# one-shot worker script text (run per job in a subprocess with its own GPU)
WORKER = r'''
import os, sys, json
sys.path.insert(0, "%(RIDR)s")
from structural_self_detector import RewriteGenerator, DynamicsTensorExtractor, build_or_load_cache
L3="%(L3)s"
src, out = sys.argv[1], sys.argv[2]
rew = RewriteGenerator(L3, device="cuda", max_new_tokens=512, do_sample=True,
                       prompt_style="faithful", use_chat_template=True, max_input_length=1024)
ext = DynamicsTensorExtractor(L3, device="cuda", max_length=512, map_max_tokens=512)
d = build_or_load_cache(data_path=src, cache_path=out, rewrite_generator=rew, extractor=ext,
                        max_samples=-1, rebuild=True, rewrite_batch_size=10, extract_batch_size=4)
print("CACHE_OK", out, {k: getattr(v,"shape",None) for k,v in d.items()})
'''

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--gpus", default="0,7,5,3,2,6,4,1")
    ap.add_argument("--min-mb", type=int, default=22000)
    ap.add_argument("--splits", default="")
    ap.add_argument("--part", default="test", choices=["test","train"], help="Which side to build. 'train' is used to cache the attacked TRAIN pairs for adversarial-training augmentation.")
    args=ap.parse_args()
    GPUS=[int(x) for x in args.gpus.split(",")]; MINMB=args.min_mb
    aroot=f"{BENCH}/data/attacks/{args.attack}"
    all_splits=[d for d in sorted(os.listdir(aroot)) if os.path.isdir(f"{aroot}/{d}")]
    splits=[s for s in (args.splits.split(",") if args.splits else all_splits) if s in all_splits]
    worker_path=f"{HERE}/_ridr_cache_worker.py"
    open(worker_path,"w").write(WORKER % dict(RIDR=RIDR, L3=L3))
    def done(split):
        return os.path.exists(f"{BENCH}/data/caches_attack/{args.attack}/{split}/{args.part}.npz")
    jobs=[s for s in splits if not done(s)]
    print(f"[ridr-attack-cache {args.attack}] {len(jobs)}/{len(splits)} splits to build",flush=True)

    def free():
        o=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"]).decode()
        return {int(l.split(",")[0]):int(l.split(",")[1]) for l in o.strip().splitlines()}
    busy={};cool={};lock=threading.Lock();cnt=[0];fails=[]
    def run(split,gpu):
        src=f"{aroot}/{split}/{args.part}.jsonl"
        od=f"{BENCH}/data/caches_attack/{args.attack}/{split}"; os.makedirs(od,exist_ok=True)
        out=f"{od}/{args.part}.npz"; log=f"{od}/build_{args.part}.log"
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        for k in ["ALL_PROXY","all_proxy","HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy"]: env.pop(k,None)
        with open(log,"w") as f:
            subprocess.run([PY, worker_path, src, out], stdout=f, stderr=subprocess.STDOUT, env=env)
        ok=os.path.exists(out)
        if ok:  # keep 5D convention (X_rew [N,1,T,L,2]); build_or_load_cache already yields it
            try:
                d=np.load(out,allow_pickle=True); m={k:d[k] for k in d.files}
                if m["X_rew"].ndim==5: pass
                elif m["X_rew"].ndim==4: m["X_rew"]=m["X_rew"][:,None]; m["M_rew"]=m["M_rew"][:,None]; np.savez_compressed(out,**m)
            except Exception as e: print("dim-fix warn",split,e,flush=True)
        with lock:
            busy[gpu]=False
            if not ok: cool[gpu]=time.time()+60; fails.append(split)
            cnt[0]+=1; print(f"[{cnt[0]}/{len(jobs)}] {'OK' if ok else 'FAIL'} {split} gpu{gpu}",flush=True)
    q=list(jobs);ths=[];retry={}
    while q or any(t.is_alive() for t in ths):
        launched=False
        if q:
            fm=free();now=time.time()
            for g in GPUS:
                with lock:
                    if busy.get(g) or cool.get(g,0)>now: continue
                if fm.get(g,0)>=MINMB:
                    s=q.pop(0)
                    with lock: busy[g]=True
                    t=threading.Thread(target=run,args=(s,g));t.start();ths.append(t);launched=True;time.sleep(5);break
        if not launched: time.sleep(8)
        with lock:
            for fx in list(fails):
                if retry.get(fx,0)<2: retry[fx]=retry.get(fx,0)+1;q.append(fx);fails.remove(fx)
    for t in ths: t.join()
    print(f"[ridr-attack-cache {args.attack} DONE] built {sum(done(s) for s in splits)}/{len(splits)} fails={fails}",flush=True)

if __name__=="__main__":
    main()
