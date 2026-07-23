#!/usr/bin/env python
"""Generate all paper-ready tables (10 methods) -> results/tables/.

  MAIN_TABLE.md      : detection AUC / TPR@5% / F1 per scenario type (5 settings + macro)
  ATTACK_TABLE.md    : attack-robustness AUC per attack (adversarial-training default)
  DETAILED_TABLE.md  : per-task breakdown (appendix)

Numbers x100. Per column: **best** bold, <u>second</u> underline. LaTeX blocks included.
Reads results/tables/per_cell_metrics.csv (main) and results/attack + results/raw_scores (attack).
"""
import os, sys, csv, json, glob, collections, statistics as st
import numpy as np
from sklearn.metrics import roc_auc_score
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
sys.path.insert(0, f"{BENCH}/core")
from metrics import compute  # uniform metric protocol

# order: ours first, then the rest; EXT = uses external detection-supervised training data
METHODS=[("ridr","RIDR",False),("repreguard","RepreGuard",False),("roberta","RoBERTa",False),
         ("l2r","L2R",True),("dna","DNA-DetectLLM",False),
         ("binoculars","Binoculars",False),("fast_detect_gpt","Fast-DetectGPT",False),("lastde","LastDE++",False),("hld","HLD",False),("imbd","ImBD",False)]
MK=[m[0] for m in METHODS]; PRETTY={m[0]:m[1] for m in METHODS}; EXT={m[0] for m in METHODS if m[2]}
SC=["within_domain","within_model","cross_model","cross_domain","single_source_ood"]
SC_H=["Within-Dom","Within-Mod","Cross-Mod","Cross-Dom","SS-OOD","Macro"]
ATT=["clean","paraphrase","polish","character","word","back_translation","data_mixing","prompt_few_shot","prompt_ICO","dipper"]
ATT_H=["Clean","Para.","Polish","Char.","Word","BackTr.","DataMix","Pmt-FS","Pmt-ICO","DIPPER"]
T4=["within_domain_arxiv","within_domain_xsum","within_domain_writing","within_domain_yelp_review"]

def marks(vals):
    idx=[i for i,v in enumerate(vals) if v is not None]
    order=sorted(idx, key=lambda i:-vals[i])
    m={}
    if order: m[order[0]]="b"
    if len(order)>1: m[order[1]]="u"
    return m

def cell(v, r, latex):
    if v is None: return "--"
    s=f"{v*100:.1f}"
    if r=="b": return f"\\textbf{{{s}}}" if latex else f"**{s}**"
    if r=="u": return f"\\underline{{{s}}}" if latex else f"<u>{s}</u>"
    return s

def name(m): return PRETTY[m]+(" $\\dagger$" if False else "")

# ---------- main table ----------
def main_table():
    rows=list(csv.DictReader(open(f"{BENCH}/results/tables/per_cell_metrics.csv")))
    def agg(m,metric,scen):
        v=[float(r[f"{m}_{metric}"]) for r in rows if r["scenario_type"]==scen]
        return st.mean(v) if v else None
    out=["# Main detection benchmark (10 methods)\n",
         "AUC / TPR@5%FPR / F1 x100, macro over 5 scenario types. **bold**=best, <u>underline</u>=2nd.\n"]
    for metric,mh in [("auc","AUROC"),("tpr5","TPR@5%FPR"),("f1","F1")]:
        cols={m:[agg(m,metric,s) for s in SC] for m in MK}
        for m in MK: cols[m].append(st.mean([x for x in cols[m] if x is not None]))
        col_marks=[marks([cols[m][i] for m in MK]) for i in range(len(SC)+1)]
        out.append(f"\n### {mh}\n")
        out.append("| Method | "+" | ".join(SC_H)+" |")
        out.append("|"+"---|"*(len(SC_H)+1))
        for i,m in enumerate(MK):
            tag=""
            cells=[cell(cols[m][j], col_marks[j].get(i), False) for j in range(len(SC)+1)]
            out.append(f"| {PRETTY[m]}{tag} | "+" | ".join(cells)+" |")
    open(f"{BENCH}/results/tables/MAIN_TABLE.md","w").write("\n".join(out)+"\n")
    return "\n".join(out)

# ---------- attack table ----------
def attack_auc(m,a):
    xs=[]
    for t in T4:
        p=(f"{BENCH}/results/raw_scores/{m}/{t}/test_scores.jsonl" if a=="clean"
           else f"{BENCH}/results/attack/{a}/{m}/{t}/test_scores.jsonl")
        if not os.path.exists(p): return None
        r=[json.loads(l) for l in open(p)]
        y=np.array([x["label"] for x in r]); s=np.array([x["score"] for x in r],float); ok=np.isfinite(s)
        xs.append(roc_auc_score(y[ok],s[ok]))
    return st.mean(xs)

def attack_table():
    cols={m:[attack_auc(m,a) for a in ATT] for m in MK}
    col_marks=[marks([cols[m][i] for m in MK]) for i in range(len(ATT))]
    out=["# Attack robustness (AUROC x100, adversarial-training default)\n",
         "Trainable detectors trained with +10% character augmentation; only `character` is seen at "
         "training time (all other columns unseen). Zero-shot detectors have no training stage. "
         "**bold**=best, <u>underline</u>=2nd.\n",
         "| Method | "+" | ".join(ATT_H)+" |", "|"+"---|"*(len(ATT_H)+1)]
    for i,m in enumerate(MK):
        tag=""
        cells=[cell(cols[m][j], col_marks[j].get(i), False) for j in range(len(ATT))]
        out.append(f"| {PRETTY[m]}{tag} | "+" | ".join(cells)+" |")
    open(f"{BENCH}/results/tables/ATTACK_TABLE.md","w").write("\n".join(out)+"\n")
    return "\n".join(out)

# ---------- detailed per-task (appendix): one table per metric, methods = columns ----------
def short(cell):
    for p in ["within_domain_","within_model_","cross_domain_","cross_model_",
              "leave_one_gen_out_","leave_one_domain_out_","single_source_ood_"]:
        if cell.startswith(p):
            tag={"leave_one_gen_out_":"LOGO-","leave_one_domain_out_":"LODO-"}.get(p,"")
            return tag+cell[len(p):].replace("_to_","->").replace("_mix","")
    return cell

def detailed_table():
    rows={r["cell"]:r for r in csv.DictReader(open(f"{BENCH}/results/tables/per_cell_metrics.csv"))}
    order=(sorted(c for c in rows if c.startswith("within_domain"))+
           sorted(c for c in rows if c.startswith("within_model"))+
           sorted(c for c in rows if c.startswith(("cross_model","leave_one_gen_out")))+
           sorted(c for c in rows if c.startswith(("cross_domain","leave_one_domain_out")))+
           sorted(c for c in rows if c.startswith("single_source_ood")))
    out=["# Detailed per-task results (appendix)\n",
         "AUROC / TPR@5% / F1 x100. Per task (row): **best** across methods bold, <u>2nd</u> underline.\n"]
    for metric,mh in [("auc","AUROC"),("tpr5","TPR@5%FPR"),("f1","F1")]:
        out.append(f"\n## {mh}\n")
        out.append("| Task | "+" | ".join(PRETTY[m] for m in MK)+" |")
        out.append("|"+"---|"*(len(MK)+1))
        for c in order:
            vals=[float(rows[c][f"{m}_{metric}"]) for m in MK]
            mk=marks(vals)
            out.append(f"| {short(c)} | "+" | ".join(cell(vals[i], mk.get(i), False) for i in range(len(MK)))+" |")
    open(f"{BENCH}/results/tables/DETAILED_TABLE.md","w").write("\n".join(out)+"\n")
    return len(order)

if __name__=="__main__":
    main_table(); attack_table(); n=detailed_table()
    print(f"[wrote] results/tables/MAIN_TABLE.md, ATTACK_TABLE.md, DETAILED_TABLE.md ({n} tasks)")
