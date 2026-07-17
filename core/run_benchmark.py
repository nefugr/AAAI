#!/usr/bin/env python
"""Benchmark orchestrator. Runs the selected methods over all tasks on a GPU pool and
produces per-sample raw score files under results/raw_scores/<method>/<task>/. Idempotent
(skips tasks already scored). Zero-shot methods are scored in one pass (all tasks); trained
methods run per-(method,task). GPU scheduling gates on free memory so it coexists with
other users' jobs.

Usage:
  python core/run_benchmark.py [--methods ridr,repreguard,...] [--gpus 0,7,3,...] [--min-mb 20000]
"""
import os, sys, json, argparse, subprocess, time, threading, glob
BENCH=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY=sys.executable
TASKS_DIR=f"{BENCH}/data/composed"
RAW=f"{BENCH}/results/raw_scores"

def load_methods():
    return json.load(open(f"{BENCH}/configs/methods.json"))

def free_mem():
    o=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"]).decode()
    return {int(l.split(",")[0]):int(l.split(",")[1]) for l in o.strip().splitlines()}

def task_done(method, cell):
    d=f"{RAW}/{method}/{cell}"
    return os.path.exists(f"{d}/train_scores.jsonl") and os.path.exists(f"{d}/test_scores.jsonl")

def run_zeroshot(method, gpu):
    log=f"{RAW}/{method}/score_all.log"; os.makedirs(f"{RAW}/{method}",exist_ok=True)
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with open(log,"w") as f:
        subprocess.run([PY, f"{BENCH}/methods/zeroshot/score_all.py","--method",method,"--gpu",str(gpu)],
                       stdout=f, stderr=subprocess.STDOUT, env=env)
    cells=os.listdir(TASKS_DIR)
    return sum(task_done(method,c) for c in cells) >= len(cells)*0.9

def run_pertask(cmd, cell, gpu):
    out=f"{RAW}/{os.path.basename(os.path.dirname(cmd))}/{cell}"; os.makedirs(out,exist_ok=True)
    env=dict(os.environ)
    subprocess.run([PY, f"{BENCH}/{cmd}", "--task-dir", f"{TASKS_DIR}/{cell}", "--out-dir", out, "--gpu", str(gpu)],
                   env=env)
    return os.path.exists(f"{out}/test_scores.jsonl")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--methods", default="")  # comma list; default = all in registry
    ap.add_argument("--gpus", default="0,7,5,3,2,6,4,1")
    ap.add_argument("--min-mb", type=int, default=20000)
    args=ap.parse_args()
    GPUS=[int(x) for x in args.gpus.split(",")]; MINMB=args.min_mb
    reg={m["name"]:m for m in load_methods()}
    names=[n for n in (args.methods.split(",") if args.methods else reg) if n in reg]
    cells=sorted(os.listdir(TASKS_DIR))
    # build job list
    jobs=[]  # (kind, method, cell_or_None, cmd_or_None)
    for n in names:
        m=reg[n]
        if m["kind"]=="zeroshot":
            if sum(task_done(n,c) for c in cells) < len(cells):
                jobs.append(("zs", n, None, None))
        else:
            for c in cells:
                if not task_done(n,c): jobs.append(("pt", n, c, m["cmd"]))
    print(f"[bench] {len(jobs)} jobs over GPUs {GPUS}", flush=True)
    busy={};cool={};lock=threading.Lock();done=[0];fails=[]
    def wrap(job, g):
        kind,method,cell,cmd=job; ok=False; t0=time.time()
        try:
            ok = run_zeroshot(method,g) if kind=="zs" else run_pertask(cmd,cell,g)
        except Exception as e:
            print(f"  EXC {method} {cell}: {e}", flush=True)
        with lock:
            busy[g]=False
            if not ok: cool[g]=time.time()+60; fails.append(job)
            done[0]+=1
            print(f"[{done[0]}/{len(jobs)}] {'OK' if ok else 'FAIL'} {method} {cell or '(all)'} gpu{g} ({time.time()-t0:.0f}s)", flush=True)
    q=list(jobs);ths=[];retry={}
    while q or any(t.is_alive() for t in ths):
        launched=False
        if q:
            fm=free_mem(); now=time.time()
            for g in GPUS:
                with lock:
                    if busy.get(g) or cool.get(g,0)>now: continue
                if fm.get(g,0)>=MINMB:
                    job=q.pop(0)
                    with lock: busy[g]=True
                    t=threading.Thread(target=wrap,args=(job,g));t.start();ths.append(t);launched=True;time.sleep(5);break
        if not launched: time.sleep(8)
        with lock:
            for fx in list(fails):
                if retry.get(fx,0)<2: retry[fx]=retry.get(fx,0)+1; q.append(fx); fails.remove(fx)
    for t in ths: t.join()
    print(f"[bench DONE] fails={[(j[1],j[2]) for j in fails]}", flush=True)
    print("[BENCHMARK_RUN_DONE]", flush=True)

if __name__=="__main__":
    main()
