#!/usr/bin/env python
"""Text-length experiment (reuses existing scores, no inference).

For the within_domain setting, bin every test sample by its own word count and compute AUROC
per length bin for a few representative detectors (one per family). Answers: does detection
degrade on short vs long text? The per-sample score files are position-aligned with the
composed test.jsonl (human, AI, human, AI, ...), so we join scores to texts by position.

Writes results/tables/EXP_length.md.
"""
import os, json, numpy as np
from sklearn.metrics import roc_auc_score
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
TASKS=["within_domain_arxiv","within_domain_xsum","within_domain_writing","within_domain_yelp_review"]
METHODS=[("ridr","RIDR"),("repreguard","RepreGuard"),("l2r","L2R"),("fast_detect_gpt","Fast-DetectGPT")]
BINS=[(0,150,"<150"),(150,225,"150-225"),(225,325,"225-325"),(325,10**9,">325")]

def sample_texts(task):
    """-> list of (text, label) in the same order the score files use (human,AI per pair)."""
    out=[]
    for l in open(f"{BENCH}/data/composed/{task}/test.jsonl"):
        r=json.loads(l)
        if r.get("original"):  out.append((r["original"],0))
        if r.get("rewritten"): out.append((r["rewritten"],1))
    return out

def bin_auc(labels, scores, lengths, lo, hi):
    k=(lengths>=lo)&(lengths<hi)&np.isfinite(scores)
    if len(set(labels[k]))<2: return None
    return roc_auc_score(labels[k], scores[k])

def main():
    # per-domain data (scores must be scored within a domain, not pooled across domains --
    # raw scores are not calibrated across domains, so we average per-domain AUC like the main table)
    dom={}
    for t in TASKS:
        st=sample_texts(t)
        L=np.array([len(x.split()) for x,_ in st]); Y=np.array([y for _,y in st])
        S={}
        for m,_ in METHODS:
            sc=[json.loads(l)["score"] for l in open(f"{BENCH}/results/raw_scores/{m}/{t}/test_scores.jsonl")]
            assert len(sc)==len(st), f"{m}/{t} misaligned"
            S[m]=np.array(sc,float)
        dom[t]=(L,Y,S)
    cnt=[int(sum(((dom[t][0]>=lo)&(dom[t][0]<hi)).sum() for t in TASKS)) for lo,hi,_ in BINS]
    out=["# Text-length experiment (AUROC x100 by word-count bin, within_domain)\n",
         "Each sample binned by its own word count; per-domain AUROC then averaged over the 4 "
         "within_domain domains (raw scores are not cross-domain calibrated). **bold**=best per bin.\n",
         "| Method | "+" | ".join(b[2] for b in BINS)+" | overall |",
         "|"+"---|"*(len(BINS)+2)]
    tab={}
    for m,_ in METHODS:
        row=[]
        for lo,hi,_ in BINS:
            vs=[bin_auc(dom[t][1],dom[t][2][m],dom[t][0],lo,hi) for t in TASKS]
            vs=[v for v in vs if v is not None]
            row.append(float(np.mean(vs)) if vs else None)
        ov=[bin_auc(dom[t][1],dom[t][2][m],dom[t][0],0,10**9) for t in TASKS]
        row.append(float(np.mean([v for v in ov if v is not None])))
        tab[m]=row
    best=[max((tab[m][i] for m,_ in METHODS if tab[m][i] is not None),default=None) for i in range(len(BINS)+1)]
    for m,name in METHODS:
        cells=[]
        for i,v in enumerate(tab[m]):
            c="--" if v is None else f"{v*100:.1f}"
            if v is not None and best[i] is not None and abs(v-best[i])<1e-9: c=f"**{c}**"
            cells.append(c)
        out.append(f"| {name} | "+" | ".join(cells)+" |")
    out.append(f"| _n samples_ | "+" | ".join(str(c) for c in cnt)+f" | {sum(cnt)} |")
    txt="\n".join(out)+"\n"
    open(f"{BENCH}/results/tables/EXP_length.md","w").write(txt)
    print(txt)

if __name__=="__main__":
    main()
