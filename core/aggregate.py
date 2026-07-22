#!/usr/bin/env python
"""Aggregate raw per-sample scores -> uniform metrics -> per-cell CSV + balanced tables.
Reads results/raw_scores/<method>/<cell>/{train,test}_scores.jsonl, computes AUC /
TPR@5%FPR / F1@train-threshold identically for every method, writes:
  results/tables/per_cell_metrics.csv
  results/tables/summary_44balanced.md   (headline table, both F1 protocols)
"""
import os, sys, json, csv
BENCH=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{BENCH}/core")
import metrics as M
RAW=f"{BENCH}/results/raw_scores"; TABLES=f"{BENCH}/results/tables"; os.makedirs(TABLES, exist_ok=True)

def load_scores(path):
    s,l=[],[]
    for line in open(path):
        d=json.loads(line); s.append(d["score"]); l.append(d["label"])
    return s,l

def main():
    reg=json.load(open(f"{BENCH}/configs/methods.json"))
    methods=[m["name"] for m in reg]; disp={m["name"]:m["display"] for m in reg}; calib={m["name"]:m.get("calibrated",False) for m in reg}
    cells=sorted(os.listdir(f"{BENCH}/data/composed"))
    # per-cell per-method metrics
    percell={}  # method -> cell -> metrics
    for m in methods:
        percell[m]={}
        for c in cells:
            d=f"{RAW}/{m}/{c}"
            if not (os.path.exists(f"{d}/train_scores.jsonl") and os.path.exists(f"{d}/test_scores.jsonl")):
                continue
            trs,trl=load_scores(f"{d}/train_scores.jsonl"); tes,tel=load_scores(f"{d}/test_scores.jsonl")
            try: percell[m][c]=M.compute(trs,trl,tes,tel)
            except Exception as e: print(f"  metric err {m}/{c}: {e}")
    # per-cell CSV
    with open(f"{TABLES}/per_cell_metrics.csv","w",newline="") as f:
        w=csv.writer(f, lineterminator="\n"); head=["cell","scenario_type"]
        for m in methods: head+=[f"{m}_auc",f"{m}_tpr5",f"{m}_f1"]
        w.writerow(head)
        for c in cells:
            row=[c, M.scenario_of(c)]
            for m in methods:
                mm=percell[m].get(c)
                if mm:
                    f1 = mm["f1_fixed_0p5"] if calib[m] else mm["f1_train_bestf1"]  # Protocol A default
                    row+=[f"{mm['auc']:.4f}",f"{mm['tpr5']:.4f}",f"{f1:.4f}"]
                else: row+=["","",""]
            w.writerow(row)
    # 44-balanced summary — both F1 protocols
    old44=set(cells)  # here all 52; the balanced macro-average uses the 5 scenario types
    def bal(m, key): return M.balanced_mean(percell[m], key)
    lines=["# Benchmark summary — 44/52-balanced (macro over 5 scenario types)\n",
           "Metrics computed uniformly from raw scores. F1 protocols: A = calibrated methods@0.5 + others@train-bestF1; B = ALL@train-bestF1.\n",
           "| Method | AUC | TPR@5% | F1 (A) | F1 (B: all train-bestF1) |","|---|---|---|---|---|"]
    rows=[]
    for m in methods:
        auc=bal(m,"auc"); tpr=bal(m,"tpr5")
        # Protocol A per-method F1 key
        from statistics import mean
        # recompute A/B balanced by substituting the chosen f1 key into a temp dict
        def bal_f1(protoA):
            tmp={c:{"f1":(v["f1_fixed_0p5"] if (protoA and calib[m]) else v["f1_train_bestf1"])} for c,v in percell[m].items()}
            return M.balanced_mean(tmp,"f1")
        rows.append((m, auc, tpr, bal_f1(True), bal_f1(False)))
    rows.sort(key=lambda r:-r[1])
    for m,auc,tpr,f1a,f1b in rows:
        lines.append(f"| {disp[m]} | {auc:.4f} | {tpr:.4f} | {f1a:.4f} | {f1b:.4f} |")
    open(f"{TABLES}/summary_balanced.md","w").write("\n".join(lines)+"\n")
    print("\n".join(lines))
    print(f"\n[*] wrote {TABLES}/per_cell_metrics.csv + summary_balanced.md")

if __name__=="__main__":
    main()
