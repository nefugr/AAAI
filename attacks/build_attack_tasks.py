#!/usr/bin/env python
"""Compose attack tasks for the robustness evaluation.

Threat model: a detector is trained with surface-perturbation adversarial augmentation and
evaluated on attacked test text (AI side only; the human `original` is left untouched).

Output: data/composed_attack/<attack>/<task>/{train,test}.jsonl
  train.jsonl = clean composed train  +  `adv_ratio` fraction of `adv_attack`-perturbed train
                pairs (labels unchanged; a perturbed AI pair is still AI). This is the
                augmented training set the RepreGuard / RoBERTa wrappers train on.
  test.jsonl  = concat of data/attacks/<attack>/<domain>_<model>/test.jsonl per the manifest's
                test domain x model lists.

Only `adv_attack` (default: character) is ever seen at training time, so every other attack
column is an unseen-attack generalization test.

Usage: python attacks/build_attack_tasks.py --attack paraphrase [--tasks within_domain_arxiv,...]
"""
import os, json, argparse
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
TASKS=f"{BENCH}/tasks"; COMPOSED=f"{BENCH}/data/composed"; ATTACKS=f"{BENCH}/data/attacks"
OUTROOT=f"{BENCH}/data/composed_attack"

def load(p): return [json.loads(l) for l in open(p) if l.strip()]

def adv_train_rows(man, adv_attack, adv_ratio):
    """clean train + adv_ratio fraction of adv_attack-perturbed train pairs (attack_ok only)."""
    clean=load(f"{COMPOSED}/{man['_task']}/train.jsonl")
    if adv_ratio<=0: return clean
    per_split=int(round(adv_ratio*len(clean))) // max(1, len(man["train_domains"])*len(man["train_models"]))
    aug=[]
    for d in man["train_domains"]:
        for m in man["train_models"]:
            p=f"{ATTACKS}/{adv_attack}/{d}_{m}/train.jsonl"
            if not os.path.exists(p):
                raise SystemExit(f"adversarial training needs {p} — run attacks/build_adv_train.sh first")
            aug += [r for r in load(p) if r.get("attack_ok")][:per_split]
    return clean+aug

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--tasks", default="", help="comma list; default = all tasks")
    ap.add_argument("--adv-ratio", type=float, default=0.10, help="adversarial augmentation, as a fraction of clean train pairs (0 disables)")
    ap.add_argument("--adv-attack", default="character", help="perturbation used for adversarial augmentation")
    args=ap.parse_args()
    all_tasks=sorted(os.listdir(TASKS))
    tasks=[t for t in (args.tasks.split(",") if args.tasks else all_tasks) if t in all_tasks]
    aroot=f"{ATTACKS}/{args.attack}"
    if not os.path.isdir(aroot): raise SystemExit(f"no attacked data at {aroot}")
    made=0; skipped=[]
    for t in tasks:
        man=json.load(open(f"{TASKS}/{t}/manifest.json")); man["_task"]=t
        test_rows=[]; missing=False
        for d in man["test_domains"]:
            for m in man["test_models"]:
                p=f"{aroot}/{d}_{m}/test.jsonl"
                if not os.path.exists(p): missing=True; break
                test_rows.extend(load(p))
            if missing: break
        if missing: skipped.append(t); continue
        od=f"{OUTROOT}/{args.attack}/{t}"; os.makedirs(od,exist_ok=True)
        with open(f"{od}/train.jsonl","w") as f:
            for r in adv_train_rows(man, args.adv_attack, args.adv_ratio):
                f.write(json.dumps(r,ensure_ascii=False)+"\n")
        with open(f"{od}/test.jsonl","w") as f:
            for r in test_rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
        made+=1
    frac=f"+{int(args.adv_ratio*100)}% {args.adv_attack}" if args.adv_ratio>0 else "clean-train"
    print(f"[attack-tasks {args.attack}] built {made} ({frac} train), skipped {len(skipped)}")
    if skipped: print("  skipped:", skipped[:8], "..." if len(skipped)>8 else "")

if __name__=="__main__":
    main()
