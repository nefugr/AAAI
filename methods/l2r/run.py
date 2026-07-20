#!/usr/bin/env python
"""L2R method wrapper (Learning to Rewrite, ACL 2025).

RAIDAR features between each text and its L2R rewrite (the L2R-tuned rewriter edits human text
more and AI text less), fed to an MLP. Rewrites come from the shared cache built by
methods/l2r/l2r_rewrite.py (results/raw_scores/l2r/_rewrites.jsonl); attacked test texts are
rewritten on demand into the same cache by the attack driver.

Reads the benchmark's uniform task dir (train/test jsonl with `original`=human, `rewritten`=AI),
trains the MLP on train, and emits uniform per-sample score files. Feature extraction is a
faithful port of the upstream raidar.py.

Usage: python methods/l2r/run.py --task-dir <dir> --out-dir <dir> [--gpu G ignored]
"""
import os, sys, json, argparse, hashlib
import numpy as np
from fuzzywuzzy import fuzz
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(os.path.dirname(HERE))
REW=f"{BENCH}/results/raw_scores/l2r/_rewrites.jsonl"
NGRAM_NUM=4

def h(t): return hashlib.md5(t.encode()).hexdigest()

# ---- faithful RAIDAR feature port (upstream raidar.py) ----
def toks(s): return [w.lower().strip() for w in s.split()]
def ngrams(t,n): return [' '.join(t[i:i+n]) for i in range(len(t)-n+1)]
def common_hierarchy(s1,s2):
    t1,t2=toks(s1),toks(s2)
    out=[len(set(t1)&set(t2))]
    for n in range(2,5):
        out.append(len(set(ngrams(t1,n))&set(ngrams(t2,n))))
    return out

def feat_vec(original, rewrite):
    raw=toks(original); r_len=len(raw)*1.0
    if r_len==0: return None
    common=common_hierarchy(original, rewrite)                 # ori vs rewrite
    avg_common=[c/1.0 for c in common]
    combined=' '+rewrite
    common_all=common_hierarchy(original, combined)
    fz=[fuzz.ratio(original,rewrite), fuzz.token_set_ratio(original,rewrite)]
    v=[c/r_len for c in avg_common]
    v+=[c/r_len for c in common]
    v+=[c/r_len for c in common_all]
    v+=fz
    return np.array(v, dtype=float)

def build_xy(rows, rewrites):
    X,y=[],[]
    for r in rows:
        for key,lab in [("original",0),("rewritten",1)]:
            t=r.get(key)
            if not t: continue
            rw=rewrites.get(h(t))
            if rw is None: continue                 # missing rewrite -> skip (should not happen)
            f=feat_vec(t, rw)
            if f is not None: X.append(f); y.append(lab)
    return np.array(X), np.array(y)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", default="0")        # unused (CPU); kept for interface parity
    args=ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rewrites={json.loads(l)["h"]:json.loads(l)["rewrite"] for l in open(REW)}
    tr=[json.loads(l) for l in open(f"{args.task_dir}/train.jsonl") if l.strip()]
    te=[json.loads(l) for l in open(f"{args.task_dir}/test.jsonl") if l.strip()]
    Xtr,ytr=build_xy(tr, rewrites); Xte,yte=build_xy(te, rewrites)
    sc=StandardScaler().fit(Xtr)
    clf=MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, activation='relu',
                      solver='adam', random_state=42)
    clf.fit(sc.transform(Xtr), ytr)
    def emit(X,y,name):
        p=clf.predict_proba(sc.transform(X))[:,1]
        with open(f"{args.out_dir}/{name}_scores.jsonl","w") as f:
            for s,l in zip(p,y): f.write(json.dumps({"score":float(s),"label":int(l)})+"\n")
    emit(Xtr,ytr,"train"); emit(Xte,yte,"test")
    print("[L2R_DONE]", os.path.basename(os.path.normpath(args.task_dir)), flush=True)

if __name__=="__main__":
    main()
