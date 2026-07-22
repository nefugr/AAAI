#!/usr/bin/env python
"""HLD (Human-LLM Detection) method wrapper.

HLD builds separate statistical language-model databases for human vs AI text — subword
N-gram, POS N-gram, dependency N-gram, and a kNN-LM semantic store (SBERT + Faiss) — then, for
each text, computes the human-vs-AI log-likelihood-ratio statistics per database as features and
trains a gradient-boosted classifier (XGBoost + Optuna). Vendored in hld_core.py.

Following HLD's own domain_exp protocol, the task TRAIN split is halved: 50% builds the
databases, 50% trains the classifier. We then score BOTH the train and test splits per-sample
(AI-class probability) and emit the benchmark's uniform score files, position-aligned with the
composed jsonl (human, AI, human, AI, ...).

Usage: python methods/hld/run.py --task-dir <dir> --out-dir <dir> --gpu G
"""
import os, sys, json, argparse, tempfile, shutil
from types import SimpleNamespace
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
BENCH=os.path.dirname(os.path.dirname(HERE))

def make_args(db_path, model_path, use_gpu):
    # defaults mirror hld_core argparse (store_false flags default True)
    return SimpleNamespace(
        db_path=db_path, model_path=model_path, use_gpu=use_gpu,
        min_vocab_freq=2,
        build_ngram=True, ngram_n=5, ngram_smooth=1e-6,
        build_cbow=False, cbow_window_left=4, cbow_window_right=4,
        build_skipgram=False, skipgram_window_size=5,
        build_knnlm=True, knn_lm_context_len=4, knn_lm_target_len=2,
        knn_lm_pca_dim=256, knn_lm_ivfpq_m=16,
        build_word_ngram=False, word_ngram_n=4,
        build_pos_ngram=True, pos_ngram_n=5,
        build_dep_ngram=True, dep_ngram_n=5,
        output_dir=db_path,
    )

def load_pairs(path):
    """Return texts/labels position-aligned with the composed jsonl (human,AI per pair),
    plus the split into human_texts / ai_texts (for HLD's build/train)."""
    texts, labels, human, ai = [], [], [], []
    for l in open(path):
        if not l.strip(): continue
        r=json.loads(l)
        h,a=r.get("original"), r.get("rewritten")
        if h: texts.append(h); labels.append(0); human.append(h)
        if a: texts.append(a); labels.append(1); ai.append(a)
    return texts, labels, human, ai

def build_X(detector, raw_feature_outputs):
    """raw per-detector (h_probs,a_probs) -> LLR-mean feature vectors in feature_names order."""
    X=[]
    for fd in raw_feature_outputs:
        stats={}
        for dname,(h,a) in fd.items():
            lr = np.array(a)-np.array(h) if h and a else np.array([])
            stats[dname]={"ratio_mean": float(np.mean(lr)) if lr.size>0 else 0.0}
        vec=[]
        for name in detector.feature_names:
            base=next((d for d in detector.detectors if name.startswith(d)), None)
            if not base: vec.append(0.0); continue
            suffix=name[len(base)+1:]
            vec.append(stats.get(base,{}).get(suffix,0.0))
        X.append(vec)
    return X

def score_split(detector, texts, LABEL_AI):
    import pandas as pd
    raw=detector._precompute_and_extract_features_batch(texts)
    X=build_X(detector, raw)
    Xdf=pd.DataFrame(X, columns=detector.feature_names)
    Xs=detector.scaler.transform(Xdf)
    ai_idx=list(detector.model.classes_).index(LABEL_AI)
    return detector.model.predict_proba(Xs)[:, ai_idx]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", default="0")
    args=ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    os.environ["HF_HUB_OFFLINE"]="1"          # SBERT/tokenizer are cached locally; never hit the network
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    os.makedirs(args.out_dir, exist_ok=True)
    sys.path.insert(0, HERE)
    import hld_core as H

    work=tempfile.mkdtemp(prefix="hld_")
    db_path=os.path.join(work,"dbs"); os.makedirs(db_path, exist_ok=True)
    model_path=os.path.join(work,"model.joblib")
    hargs=make_args(db_path, model_path, use_gpu=True)

    try:
        # ---- load task train/test (pair jsonl) ----
        tr_texts, tr_labels, tr_human, tr_ai = load_pairs(f"{args.task_dir}/train.jsonl")
        te_texts, te_labels, te_human, te_ai = load_pairs(f"{args.task_dir}/test.jsonl")

        # ---- HLD domain_exp split: 50% build DBs, 50% train classifier ----
        nh=len(tr_human)//2; na=len(tr_ai)//2
        db_human, db_ai   = tr_human[nh:], tr_ai[na:]
        cl_human, cl_ai   = tr_human[:nh], tr_ai[:na]
        print(f"[hld] build DBs on {len(db_human)}H/{len(db_ai)}A, train clf on {len(cl_human)}H/{len(cl_ai)}A", flush=True)

        H.build_databases_task(hargs, db_human, db_ai)
        detector = H.AITextDetector(db_path, use_gpu=True, args=hargs)
        detector.train(cl_human, cl_ai, model_path)

        # ---- score both splits per-sample (AI probability), aligned to composed order ----
        for name, texts, labels in [("train", tr_texts, tr_labels), ("test", te_texts, te_labels)]:
            probs=score_split(detector, texts, H.LABEL_AI)
            with open(f"{args.out_dir}/{name}_scores.jsonl","w") as f:
                for s,l in zip(probs, labels):
                    f.write(json.dumps({"score":float(s),"label":int(l)})+"\n")
        print("[HLD_DONE]", os.path.basename(os.path.normpath(args.task_dir)), flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)

if __name__=="__main__":
    main()
