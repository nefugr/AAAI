#!/usr/bin/env python
"""Aggregate attack-eval scores into a robustness table: for each method, clean vs each
attack (AUC / TPR@5% / F1@train-threshold), averaged over the given base tasks. Uses the
same uniform metric protocol as the main benchmark (core/metrics.py). Writes
results/tables/attack_robustness.md + attack_per_cell.csv.
"""
import os, sys, json, argparse
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
sys.path.insert(0, f"{BENCH}/core"); import metrics as M
RAWCLEAN=f"{BENCH}/results/raw_scores"; ATT=f"{BENCH}/results/attack"; TABLES=f"{BENCH}/results/tables"

def load(p):
    s,l=[],[]
    for line in open(p): d=json.loads(line); s.append(d["score"]); l.append(d["label"])
    return s,l

def cell_metrics(dirpath):
    import numpy as np
    tr=f"{dirpath}/train_scores.jsonl"; te=f"{dirpath}/test_scores.jsonl"
    if not (os.path.exists(tr) and os.path.exists(te)): return None
    trs,trl=load(tr); tes,tel=load(te)
    trs,trl=np.asarray(trs,float),np.asarray(trl,int); tes,tel=np.asarray(tes,float),np.asarray(tel,int)
    # drop non-finite scores (a method may have failed on some samples)
    trm=np.isfinite(trs); tem=np.isfinite(tes)
    trs,trl,tes,tel=trs[trm],trl[trm],tes[tem],tel[tem]
    if len(np.unique(tel))<2 or len(np.unique(trl))<2 or len(tes)==0: return None
    return M.compute(trs,trl,tes,tel)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--attacks", required=True)
    ap.add_argument("--tasks", required=True)
    args=ap.parse_args()
    attacks=args.attacks.split(","); tasks=args.tasks.split(",")
    reg=json.load(open(f"{BENCH}/configs/methods.json"))
    methods=[m["name"] for m in reg]; disp={m["name"]:m["display"] for m in reg}; calib={m["name"]:m.get("calibrated",False) for m in reg}
    os.makedirs(TABLES,exist_ok=True)
    def f1key(m): return "f1_fixed_0p5" if calib[m] else "f1_train_bestf1"
    import numpy as np
    def avg(method, cond):  # cond: "clean" or attack name
        aucs,tprs,f1s=[],[],[]
        for t in tasks:
            d = f"{RAWCLEAN}/{method}/{t}" if cond=="clean" else f"{ATT}/{cond}/{method}/{t}"
            mm=cell_metrics(d)
            if mm: aucs.append(mm["auc"]); tprs.append(mm["tpr5"]); f1s.append(mm[f1key(method)])
        m3=lambda x: float(np.mean(x)) if x else float("nan")
        return m3(aucs),m3(tprs),m3(f1s),len(aucs)
    # per-cell csv
    rows=[]
    for method in methods:
        for cond in ["clean"]+attacks:
            for t in tasks:
                d=f"{RAWCLEAN}/{method}/{t}" if cond=="clean" else f"{ATT}/{cond}/{method}/{t}"
                mm=cell_metrics(d)
                if mm: rows.append((method,cond,t,mm["auc"],mm["tpr5"],mm[f1key(method)]))
    with open(f"{TABLES}/attack_per_cell.csv","w") as f:
        f.write("method,condition,task,auc,tpr5,f1\n")
        for r in rows: f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.4f},{r[4]:.4f},{r[5]:.4f}\n")
    # robustness table (AUC / F1, clean vs attacks)
    lines=[f"# Attack robustness (avg over {len(tasks)} base tasks: {', '.join(tasks)})\n",
           "Metric = AUC / F1@train-threshold, uniform protocol. Δ = attacked − clean.\n"]
    hdr="| Method | clean AUC | "+" | ".join(f"{a} AUC (Δ)" for a in attacks)+" | clean F1 | "+" | ".join(f"{a} F1 (Δ)" for a in attacks)+" |"
    lines.append(hdr); lines.append("|"+"---|"*(2+2*len(attacks)))
    for method in methods:
        ca,ct,cf,_=avg(method,"clean")
        cells=[f"{ca:.3f}"]
        for a in attacks:
            aa,at,af,_=avg(method,a); cells.append(f"{aa:.3f} ({aa-ca:+.3f})")
        cells.append(f"{cf:.3f}")
        for a in attacks:
            aa,at,af,_=avg(method,a); cells.append(f"{af:.3f} ({af-cf:+.3f})")
        lines.append(f"| {disp[method]} | "+" | ".join(cells)+" |")
    open(f"{TABLES}/attack_robustness.md","w").write("\n".join(lines)+"\n")
    print("\n".join(lines))
    print(f"\n[*] wrote {TABLES}/attack_robustness.md + attack_per_cell.csv")

if __name__=="__main__":
    main()
