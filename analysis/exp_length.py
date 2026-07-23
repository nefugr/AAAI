#!/usr/bin/env python
"""Text-length experiment (reuses existing within_domain scores, no inference).

Setting: the 4 within_domain tasks (arxiv, xsum, writing, yelp_review). TRAIN split = that
domain's within_domain train (560 pairs/domain, all 4 generators); TEST split = that domain's
within_domain test (140 pairs/domain). We reuse the main-benchmark per-sample scores (RIDR is
the 3-seed ensemble), bin every TEST sample by its own word count, and report AUROC / TPR@5%FPR
/ F1 per length bin, per-domain then averaged over the 4 domains (raw scores are not
cross-domain calibrated). F1 uses each domain's train-best-F1 threshold (Protocol B), so a
bin's F1 reflects how the domain-calibrated operating point holds at that length.

Writes results/tables/EXP_length.md (three sub-tables: AUROC, TPR@5%FPR, F1).
"""
import os, json, numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, precision_recall_curve
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
TASKS=["within_domain_arxiv","within_domain_xsum","within_domain_writing","within_domain_yelp_review"]
METHODS=[("ridr","RIDR"),("repreguard","RepreGuard"),("l2r","L2R"),("fast_detect_gpt","Fast-DetectGPT"),("hld","HLD"),("imbd","ImBD")]
BINS=[(0,150,"<150"),(150,225,"150-225"),(225,325,"225-325"),(325,10**9,">325")]

def sample_texts(task):
    out=[]
    for l in open(f"{BENCH}/data/composed/{task}/test.jsonl"):
        r=json.loads(l)
        if r.get("original"):  out.append((r["original"],0))
        if r.get("rewritten"): out.append((r["rewritten"],1))
    return out

def best_f1_thr(y, s):
    if len(np.unique(y))<2: return 0.5
    p,r,t=precision_recall_curve(y,s)
    if len(t)==0: return 0.5
    d=p[:-1]+r[:-1]; f=np.where(d>0, 2*p[:-1]*r[:-1]/d, 0.0)
    return float(t[int(np.argmax(f))])

def bin_metric(y, s, L, lo, hi, kind, thr=None):
    k=(L>=lo)&(L<hi)&np.isfinite(s)
    yy,ss=y[k],s[k]
    if len(set(yy))<2: return None
    if kind=="auc": return roc_auc_score(yy,ss)
    if kind=="tpr":
        fpr,tpr,_=roc_curve(yy,ss); ok=np.where(fpr<=0.05)[0]; return float(tpr[ok].max()) if len(ok) else 0.0
    if kind=="f1": return f1_score(yy,(ss>=thr).astype(int),zero_division=0)

def main():
    dom={}
    for t in TASKS:
        st=sample_texts(t)
        L=np.array([len(x.split()) for x,_ in st]); Y=np.array([y for _,y in st])
        S={}; THR={}
        for m,_ in METHODS:
            sc=[json.loads(l)["score"] for l in open(f"{BENCH}/results/raw_scores/{m}/{t}/test_scores.jsonl")]
            assert len(sc)==len(st), f"{m}/{t} misaligned"
            S[m]=np.array(sc,float)
            # domain train-best-F1 threshold (Protocol B)
            tr=[json.loads(l) for l in open(f"{BENCH}/results/raw_scores/{m}/{t}/train_scores.jsonl")]
            THR[m]=best_f1_thr(np.array([x["label"] for x in tr]), np.array([x["score"] for x in tr],float))
        dom[t]=(L,Y,S,THR)
    cnt=[int(sum(((dom[t][0]>=lo)&(dom[t][0]<hi)).sum() for t in TASKS)) for lo,hi,_ in BINS]

    def sub_table(kind, title):
        lines=[f"\n### {title}\n",
               "| Method | "+" | ".join(b[2] for b in BINS)+" | overall |",
               "|"+"---|"*(len(BINS)+2)]
        tab={}
        for m,_ in METHODS:
            row=[]
            for lo,hi,_ in BINS:
                vs=[bin_metric(dom[t][1],dom[t][2][m],dom[t][0],lo,hi,kind,dom[t][3][m]) for t in TASKS]
                vs=[v for v in vs if v is not None]
                row.append(float(np.mean(vs)) if vs else None)
            ov=[bin_metric(dom[t][1],dom[t][2][m],dom[t][0],0,10**9,kind,dom[t][3][m]) for t in TASKS]
            ov=[v for v in ov if v is not None]
            row.append(float(np.mean(ov)) if ov else None)
            tab[m]=row
        best=[max((tab[m][i] for m,_ in METHODS if tab[m][i] is not None),default=None) for i in range(len(BINS)+1)]
        for m,name in METHODS:
            cells=[]
            for i,v in enumerate(tab[m]):
                c="--" if v is None else f"{v*100:.1f}"
                if v is not None and best[i] is not None and abs(v-best[i])<1e-9: c=f"**{c}**"
                cells.append(c)
            lines.append(f"| {name} | "+" | ".join(cells)+" |")
        return "\n".join(lines)

    out=["# Text-length experiment (within_domain, by word-count bin, x100)\n",
         "Reuses main-benchmark within_domain scores (RIDR = 3-seed ensemble). TRAIN = each "
         "domain's within_domain train (560 pairs, 4 generators); TEST = its within_domain test "
         "(140 pairs). Each TEST sample binned by its own word count; per-domain metric then "
         "averaged over the 4 domains. F1 uses each domain's train-best-F1 threshold. "
         "**bold**=best per bin.\n"]
    out.append(sub_table("auc","AUROC"))
    out.append(sub_table("tpr","TPR@5%FPR"))
    out.append(sub_table("f1","F1 (domain train-threshold)"))
    out.append(f"\n| _n samples_ | "+" | ".join(str(c) for c in cnt)+f" | {sum(cnt)} |")
    txt="\n".join(out)+"\n"
    open(f"{BENCH}/results/tables/EXP_length.md","w").write(txt)
    print(txt)

if __name__=="__main__":
    main()
