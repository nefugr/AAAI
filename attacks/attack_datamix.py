#!/usr/bin/env python
"""Data-mixing attack (DetectRL data_mixing): interleave HUMAN sentences into the AI text so
a document becomes part-human, part-AI, evading detectors that expect a homogeneous signal.
Pure Python (regex sentence split, no nltk). The mixed text replaces `rewritten` (label
stays 1 = AI-involved); the paired human `original` is unchanged.

Usage: python attacks/attack_datamix.py --all [--rate 0.5] [--seed 42]
"""
import os, sys, json, argparse, re, random
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
DATA=f"{BENCH}/data/splits"; OUT=f"{BENCH}/data/attacks"

def sents(text):
    parts=re.split(r'(?<=[.!?])\s+', text.strip())
    return [p for p in parts if p.strip()]

def mix(ai_text, human_text, rate, rng):
    ai=sents(ai_text); hu=sents(human_text)
    if not ai or not hu: return ai_text
    out=[]
    for i,s in enumerate(ai):
        out.append(s)
        # after some AI sentences, insert a human sentence
        if rng.random() < rate and hu:
            out.append(hu[rng.randrange(len(hu))])
    return " ".join(out)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--split"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--part", default="test", choices=["test","train"])
    ap.add_argument("--rate", type=float, default=0.5, help="prob. of inserting a human sentence after each AI sentence")
    ap.add_argument("--seed", type=int, default=42)
    args=ap.parse_args()
    splits=[d for d in sorted(os.listdir(DATA)) if os.path.isdir(f"{DATA}/{d}")] if args.all else [args.split]
    for split in splits:
        src=f"{DATA}/{split}/{args.part}.jsonl"
        if not os.path.exists(src): continue
        rows=[json.loads(l) for l in open(src)]
        outdir=f"{OUT}/data_mixing/{split}"; os.makedirs(outdir,exist_ok=True)
        with open(f"{outdir}/{args.part}.jsonl","w") as f:
            for j,r in enumerate(rows):
                rng=random.Random(args.seed*100000+j)
                nr=dict(r); nr["rewritten_clean"]=r["rewritten"]
                nr["rewritten"]=mix(r["rewritten"], r["original"], args.rate, rng)
                nr["attack"]="data_mixing"; nr["attack_ok"]=True
                f.write(json.dumps(nr,ensure_ascii=False)+"\n")
        print(f"[{split}/data_mixing] wrote {len(rows)} -> {outdir}/{args.part}.jsonl",flush=True)

if __name__=="__main__":
    main()
