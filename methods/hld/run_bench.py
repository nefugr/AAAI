#!/usr/bin/env python
"""Run HLD across all composed tasks with a GPU worker pool (idempotent).

Each task is independent (HLD builds its own DBs + trains its own classifier), so we schedule
one task per GPU and skip any task whose test_scores.jsonl already exists.

Usage: python methods/hld/run_bench.py --gpus 0,1,2,3,4,5,6,7 [--tasks a,b,...]
"""
import os, sys, argparse, subprocess, threading
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(os.path.dirname(HERE))
PY=sys.executable
RUN=f"{HERE}/run.py"
COMPOSED=f"{BENCH}/data/composed"
OUT=f"{BENCH}/results/raw_scores/hld"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--tasks", default="")
    args=ap.parse_args()
    gpus=[g.strip() for g in args.gpus.split(",")]
    if args.tasks:
        tasks=[t.strip() for t in args.tasks.split(",")]
    else:
        tasks=sorted(d for d in os.listdir(COMPOSED)
                     if os.path.exists(f"{COMPOSED}/{d}/train.jsonl") and os.path.exists(f"{COMPOSED}/{d}/test.jsonl"))
    todo=[t for t in tasks if not os.path.exists(f"{OUT}/{t}/test_scores.jsonl")]
    print(f"[hld] {len(tasks)} tasks, {len(todo)} to run on GPUs {gpus}", flush=True)
    lock=threading.Lock(); q=list(todo); done=[0]
    def worker(gpu):
        while True:
            with lock:
                if not q: return
                t=q.pop(0)
            od=f"{OUT}/{t}"; os.makedirs(od, exist_ok=True)
            with open(f"{od}/run.log","w") as f:
                subprocess.run([PY, RUN, "--task-dir", f"{COMPOSED}/{t}", "--out-dir", od, "--gpu", gpu],
                               stdout=f, stderr=subprocess.STDOUT)
            ok=os.path.exists(f"{od}/test_scores.jsonl")
            with lock:
                done[0]+=1
                print(f"[{done[0]}/{len(todo)}] {t} (gpu{gpu}) {'OK' if ok else 'FAIL'}", flush=True)
    ths=[threading.Thread(target=worker,args=(g,)) for g in gpus]
    [t.start() for t in ths]; [t.join() for t in ths]
    print("[hld] all done", flush=True)

if __name__=="__main__":
    main()
