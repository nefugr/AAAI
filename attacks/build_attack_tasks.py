#!/usr/bin/env python
"""Compose attack tasks: for each base task, train stays CLEAN and test becomes ATTACKED
(attack-generalization = a detector trained/calibrated on clean data, evaluated on attacked
text). Output: data/composed_attack/<attack>/<task>/{train,test}.jsonl.

train.jsonl  = the clean composed task's train (copied from data/composed/<task>/train.jsonl)
test.jsonl   = concat of data/attacks/<attack>/<domain>_<model>/test.jsonl per the manifest's
               test domain×model lists (human `original` unchanged; `rewritten` = attacked AI)

Usage: python attacks/build_attack_tasks.py --attack paraphrase [--tasks within_domain_arxiv,...]
"""
import os, json, argparse, shutil
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
TASKS=f"{BENCH}/tasks"; COMPOSED=f"{BENCH}/data/composed"; ATTACKS=f"{BENCH}/data/attacks"
OUTROOT=f"{BENCH}/data/composed_attack"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--tasks", default="", help="comma list; default = all tasks")
    args=ap.parse_args()
    all_tasks=sorted(os.listdir(TASKS))
    tasks=[t for t in (args.tasks.split(",") if args.tasks else all_tasks) if t in all_tasks]
    aroot=f"{ATTACKS}/{args.attack}"
    if not os.path.isdir(aroot): raise SystemExit(f"no attacked data at {aroot} (run attack_gpt.py first)")
    made=0; skipped=[]
    for t in tasks:
        man=json.load(open(f"{TASKS}/{t}/manifest.json"))
        # attacked test = concat attacked splits for test domains×models
        test_rows=[]; missing=False
        for d in man["test_domains"]:
            for m in man["test_models"]:
                p=f"{aroot}/{d}_{m}/test.jsonl"
                if not os.path.exists(p): missing=True; break
                test_rows.extend(json.loads(l) for l in open(p))
            if missing: break
        if missing: skipped.append(t); continue
        od=f"{OUTROOT}/{args.attack}/{t}"; os.makedirs(od,exist_ok=True)
        shutil.copy(f"{COMPOSED}/{t}/train.jsonl", f"{od}/train.jsonl")   # clean train
        with open(f"{od}/test.jsonl","w") as f:
            for r in test_rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
        made+=1
    print(f"[attack-tasks {args.attack}] built {made}, skipped {len(skipped)} (missing attacked splits)")
    if skipped: print("  skipped:", skipped[:8], "..." if len(skipped)>8 else "")
    print(f"  -> {OUTROOT}/{args.attack}/")

if __name__=="__main__":
    main()
