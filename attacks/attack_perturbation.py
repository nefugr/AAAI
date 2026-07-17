#!/usr/bin/env python
"""Character-level perturbation attack (DeepWordBug-style adversarial typos), pure Python
(no external deps). Perturbs a fraction of words in the AI text with a random character
operation (swap adjacent / delete / insert / substitute), preserving overall readability.
Human text unchanged. Reproducible via a fixed seed.

Usage: python attacks/attack_perturbation.py --all [--rate 0.12] [--part test]
"""
import os, sys, json, argparse, random, string
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
DATA=f"{BENCH}/data/splits"; OUT=f"{BENCH}/data/attacks"

def perturb_word(w, rng):
    if len(w) < 4: return w  # leave short tokens alone
    op = rng.choice(["swap","delete","insert","sub"])
    i = rng.randrange(1, len(w)-1)  # keep first char (DeepWordBug style)
    if op=="swap" and i < len(w)-1:
        return w[:i] + w[i+1] + w[i] + w[i+2:]
    if op=="delete":
        return w[:i] + w[i+1:]
    if op=="insert":
        return w[:i] + rng.choice(string.ascii_lowercase) + w[i:]
    return w[:i] + rng.choice(string.ascii_lowercase) + w[i+1:]  # sub

def perturb_text(text, rate, seed):
    rng = random.Random(seed)
    words = text.split()
    n = len(words)
    if n == 0: return text
    k = max(1, int(rate * n))
    idxs = rng.sample(range(n), min(k, n))
    for i in idxs:
        words[i] = perturb_word(words[i], rng)
    return " ".join(words)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--split"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--part", default="test", choices=["test","train"])
    ap.add_argument("--rate", type=float, default=0.12, help="fraction of words to perturb")
    ap.add_argument("--seed", type=int, default=42)
    args=ap.parse_args()
    splits=[d for d in sorted(os.listdir(DATA)) if os.path.isdir(f"{DATA}/{d}")] if args.all else [args.split]
    for split in splits:
        src=f"{DATA}/{split}/{args.part}.jsonl"
        if not os.path.exists(src): continue
        rows=[json.loads(l) for l in open(src)]
        outdir=f"{OUT}/perturbation/{split}"; os.makedirs(outdir,exist_ok=True)
        with open(f"{outdir}/{args.part}.jsonl","w") as f:
            for j,r in enumerate(rows):
                nr=dict(r)
                nr["rewritten_clean"]=r["rewritten"]
                nr["rewritten"]=perturb_text(r["rewritten"], args.rate, args.seed*100000+j)
                nr["attack"]="perturbation"; nr["attack_ok"]=True
                f.write(json.dumps(nr,ensure_ascii=False)+"\n")
        print(f"[{split}/perturbation] wrote {len(rows)} -> {outdir}/{args.part}.jsonl",flush=True)

if __name__=="__main__":
    main()
