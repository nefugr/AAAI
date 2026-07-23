#!/usr/bin/env python
"""Run all methods on attack tasks and write per-sample scores to results/attack/.

For each (attack, base_task): the attack task = CLEAN train + ATTACKED test.
  - zero-shot methods: reuse the clean train scores (identical texts) from
    results/raw_scores/<m>/<task>/train_scores.jsonl, and score the ATTACKED test texts.
  - repreguard / roberta: call the method wrapper on data/composed_attack/<attack>/<task>
    (trains/calibrates on clean train, evaluates on attacked test text) — no change needed.
  - ridr: recompose train from clean caches + test from data/caches_attack/<attack> and run.

Output: results/attack/<attack>/<method>/<task>/{train,test}_scores.jsonl (uniform format).
Idempotent. GPU-pool for the heavy methods; registered batch attack scorers load once per attack.
Usage: python attacks/run_attack_eval.py --attacks paraphrase,polish --tasks within_domain_arxiv,... [--gpus ...]
"""
import os, sys, json, argparse, subprocess, time, threading, glob
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
sys.path.insert(0, f"{BENCH}/core")
PY=sys.executable
COMPATT=f"{BENCH}/data/composed_attack"; RAWCLEAN=f"{BENCH}/results/raw_scores"
OUT=f"{BENCH}/results/attack"
ZERO=["binoculars","fast_detect_gpt","lastde","dna","imbd"]

def free_mem():
    o=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"]).decode()
    return {int(l.split(",")[0]):int(l.split(",")[1]) for l in o.strip().splitlines()}

def zeroshot_scores(method, attack, task, gpu):
    """Run the zero-shot scorer in its OWN process (isolated CUDA_VISIBLE_DEVICES)."""
    od=f"{OUT}/{attack}/{method}/{task}"; os.makedirs(od,exist_ok=True)
    if os.path.exists(f"{od}/test_scores.jsonl") and os.path.exists(f"{od}/train_scores.jsonl"): return True
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    for k in ["ALL_PROXY","all_proxy","HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy"]: env.pop(k,None)
    with open(f"{od}/run.log","w") as f:
        subprocess.run([PY, f"{HERE}/_zeroshot_attack_worker.py", method, attack, task, od, BENCH],
                       stdout=f, stderr=subprocess.STDOUT, env=env)
    return os.path.exists(f"{od}/train_scores.jsonl") and os.path.exists(f"{od}/test_scores.jsonl")

def wrapper_scores(method, attack, task, gpu, adv_ratio=0.10, adv_attack="character"):
    od=f"{OUT}/{attack}/{method}/{task}"; os.makedirs(od,exist_ok=True)
    if os.path.exists(f"{od}/test_scores.jsonl") and os.path.exists(f"{od}/train_scores.jsonl"): return True
    # RepreGuard / RoBERTa read train.jsonl from the composed_attack task dir, which
    # build_attack_tasks.py already fills with the adversarially-augmented train. RIDR reads
    # a recomposed structural cache, so it needs the adv ratio passed through explicitly.
    cmd=[PY, f"{BENCH}/methods/{method}/run.py",
         "--task-dir", f"{COMPATT}/{attack}/{task}", "--out-dir", od, "--gpu", str(gpu)]
    if method=="ridr":
        cmd += ["--manifest-task", task, "--test-cache-root", f"{BENCH}/data/caches_attack/{attack}",
                "--adv-train-ratio", str(adv_ratio), "--adv-train-attack", adv_attack]
    subprocess.run(cmd)
    return os.path.exists(f"{od}/test_scores.jsonl")

def batch_attack_scores(method, spec, attack, tasks, gpu):
    """Run a registered scorer that loads once and emits every task for one attack."""
    cmd=[PY, f"{BENCH}/{spec['attack_cmd']}", "--attack", attack,
         "--tasks", ",".join(tasks), "--gpu", str(gpu)]
    subprocess.run(cmd)
    return all(os.path.exists(f"{OUT}/{attack}/{method}/{task}/train_scores.jsonl") and
               os.path.exists(f"{OUT}/{attack}/{method}/{task}/test_scores.jsonl")
               for task in tasks)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--attacks", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--gpus", default="0,7,5,3,2,6,4,1")
    ap.add_argument("--min-mb", type=int, default=22000)
    ap.add_argument("--adv-ratio", type=float, default=0.10, help="adversarial training ratio for RIDR (RepreGuard/RoBERTa get it from the augmented composed_attack train.jsonl)")
    ap.add_argument("--adv-attack", default="character")
    ap.add_argument("--methods", default="", help="comma list to restrict to (default = all in methods.json)")
    args=ap.parse_args()
    GPUS=[int(x) for x in args.gpus.split(",")]; MINMB=args.min_mb
    ADV_RATIO=args.adv_ratio; ADV_ATTACK=args.adv_attack
    attacks=args.attacks.split(","); tasks=args.tasks.split(",")
    reg={m["name"]:m for m in json.load(open(f"{BENCH}/configs/methods.json"))}
    if args.methods:
        keep=set(args.methods.split(",")); reg={k:v for k,v in reg.items() if k in keep}
    jobs=[]
    for atk in attacks:
        for m,spec in reg.items():
            if spec.get("attack_cmd"):
                if any(not (os.path.exists(f"{OUT}/{atk}/{m}/{task}/test_scores.jsonl") and
                            os.path.exists(f"{OUT}/{atk}/{m}/{task}/train_scores.jsonl"))
                       for task in tasks):
                    jobs.append((m, atk, "__all__"))
                continue
            for task in tasks:
                od=f"{OUT}/{atk}/{m}/{task}"
                if os.path.exists(f"{od}/test_scores.jsonl") and os.path.exists(f"{od}/train_scores.jsonl"): continue
                jobs.append((m, atk, task))
    print(f"[attack-eval] {len(jobs)} jobs", flush=True)
    busy={};cool={};lock=threading.Lock();done=[0];fails=[]
    def wrap(job,g):
        m,atk,task=job; ok=False; t0=time.time()
        try:
            if task=="__all__": ok=batch_attack_scores(m,reg[m],atk,tasks,g)
            elif m in ZERO: ok=zeroshot_scores(m,atk,task,g)
            else: ok=wrapper_scores(m,atk,task,g,ADV_RATIO,ADV_ATTACK)
        except Exception as e: print(f"  EXC {m} {atk} {task}: {e}",flush=True)
        with lock:
            busy[g]=False
            if not ok: cool[g]=time.time()+60; fails.append(job)
            done[0]+=1
            print(f"[{done[0]}/{len(jobs)}] {'OK' if ok else 'FAIL'} {m} {atk} {task} gpu{g} ({time.time()-t0:.0f}s)",flush=True)
    q=list(jobs);ths=[];retry={}
    while q or any(t.is_alive() for t in ths):
        launched=False
        if q:
            fm=free_mem();now=time.time()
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
                if retry.get(fx,0)<2: retry[fx]=retry.get(fx,0)+1;q.append(fx);fails.remove(fx)
    for t in ths: t.join()
    print(f"[attack-eval DONE] fails={[(j[0],j[1],j[2]) for j in fails]}",flush=True)
    print("[ATTACK_EVAL_DONE]",flush=True)

if __name__=="__main__":
    main()
