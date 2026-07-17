"""Uniform metric protocol for the detection benchmark.

Every method emits per-sample AI-likelihood scores on BOTH the train and test split of
a task (higher score = more likely machine-generated, label 1 = AI, 0 = human). All
metrics are computed HERE from those raw scores, so every method is scored identically:

  - AUC        : threshold-free ranking quality (roc_auc on test).
  - TPR@5%FPR  : threshold-free operating point (TPR at 5% FPR on test).
  - F1@tau     : DEPLOYMENT F1. tau is chosen on TRAIN only (never peeks at test),
                 then applied to test. Two conventions are provided:
                   * f1_train_bestf1 : tau = argmax_t F1(train, score>=t)   [Protocol B, uniform]
                   * f1_fixed_0p5    : tau = 0.5                            [for calibrated
                                       classifiers whose 0.5 is the train-calibrated point]

No test labels are ever used to pick a threshold -> no test leakage, identical protocol
across RIDR / RepreGuard / RoBERTa / Binoculars / Fast-DetectGPT / LastDE++.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, f1_score


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.05) -> float:
    labels = np.asarray(labels); scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(labels, scores)
    ok = np.where(fpr <= target_fpr)[0]
    return float(np.max(tpr[ok])) if len(ok) else 0.0


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold on these (train) scores that maximizes F1. Vectorized via the
    precision-recall curve (O(n log n))."""
    from sklearn.metrics import precision_recall_curve
    labels = np.asarray(labels); scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if len(thresholds) == 0:
        return 0.5
    denom = precision[:-1] + recall[:-1]
    f1s = np.where(denom > 0, 2 * precision[:-1] * recall[:-1] / denom, 0.0)
    return float(thresholds[int(np.argmax(f1s))])


def compute(train_scores, train_labels, test_scores, test_labels) -> dict:
    """Uniform metrics from raw train+test per-sample scores."""
    trs = np.asarray(train_scores, dtype=float); trl = np.asarray(train_labels, dtype=int)
    tes = np.asarray(test_scores, dtype=float);  tel = np.asarray(test_labels, dtype=int)
    auc = float(roc_auc_score(tel, tes)) if len(np.unique(tel)) >= 2 else 0.5
    tpr5 = tpr_at_fpr(tel, tes, 0.05)
    tau_b = best_f1_threshold(trl, trs)                     # Protocol B: train best-F1
    f1_b = float(f1_score(tel, (tes >= tau_b).astype(int), zero_division=0))
    f1_a = float(f1_score(tel, (tes >= 0.5).astype(int), zero_division=0))  # Protocol A: fixed 0.5
    return {
        "auc": auc,
        "tpr5": tpr5,
        "f1_train_bestf1": f1_b,      # uniform deployment F1 (Protocol B)
        "tau_train_bestf1": tau_b,
        "f1_fixed_0p5": f1_a,         # for calibrated methods (Protocol A)
        "n_train": int(len(trl)),
        "n_test": int(len(tel)),
    }


# ---- balanced aggregation over the 5 canonical scenario types ----
SCENARIO_TYPES = ["within_domain", "cross_domain", "within_model", "cross_model", "single_source_ood"]

def scenario_of(cell: str) -> str:
    if cell.startswith("leave_one_domain_out"):
        return "cross_domain"
    if cell.startswith("leave_one_gen_out"):
        return "cross_model"
    for p in SCENARIO_TYPES:
        if cell.startswith(p):
            return p
    return "custom"


def balanced_mean(per_cell: dict, metric_key: str, cells_in_set=None) -> float:
    """Macro-average over the scenario types present (each type weighted equally)."""
    from collections import defaultdict
    groups = defaultdict(list)
    for cell, m in per_cell.items():
        if cells_in_set is not None and cell not in cells_in_set:
            continue
        if metric_key in m and m[metric_key] is not None:
            groups[scenario_of(cell)].append(m[metric_key])
    per_type = [np.mean(v) for v in groups.values() if v]
    return float(np.mean(per_type)) if per_type else float("nan")
