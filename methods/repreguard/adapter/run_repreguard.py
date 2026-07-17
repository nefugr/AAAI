"""Run the RepreGuard baseline on benchmark composed tasks.

Each JSONL row is a pair:

    original  -> human label 0
    rewritten -> AI label 1

RepreGuard learns a representation direction from the train pairs, then scores
both train and test texts with larger scores meaning "more likely AI".
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve

from repreguard_detector import RepreGuardDetector


DEFAULT_MODEL_NAME_OR_PATH = "/ssd/guorui/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if raw:
                records.append(json.loads(raw))
    return records


def resolve_experiment_dir(input_value: str, composed_dir: Path) -> Path:
    candidate = Path(input_value)
    if candidate.is_dir():
        return candidate
    return composed_dir / input_value


def infer_output_dir(test_file: Path, output_root: Path, experiment_dir: Path | None) -> Path:
    if experiment_dir is not None:
        return output_root / experiment_dir.name
    return output_root / test_file.parent.name


def paired_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for record in records:
        original = (record.get("original") or "").strip()
        rewritten = (record.get("rewritten") or "").strip()
        if not original or not rewritten:
            continue
        metadata = {
            "pair_id": str(record.get("pair_id", "")),
            "domain": record.get("domain"),
            "model_alias": record.get("model_alias"),
            "source_id": record.get("source_id"),
        }
        pairs.append({**metadata, "human_text": original, "ai_text": rewritten})
    return pairs


def expand_pair_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for record in records:
        metadata = {
            "pair_id": str(record.get("pair_id", "")),
            "domain": record.get("domain"),
            "model_alias": record.get("model_alias"),
            "source_id": record.get("source_id"),
        }
        original = (record.get("original") or "").strip()
        rewritten = (record.get("rewritten") or "").strip()
        if original:
            examples.append({**metadata, "text_role": "original", "label": 0, "label_name": "human", "text": original})
        if rewritten:
            examples.append({**metadata, "text_role": "rewritten", "label": 1, "label_name": "ai", "text": rewritten})
    return examples


def expand_selected_pairs(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for pair in pairs:
        metadata = {
            "pair_id": str(pair.get("pair_id", "")),
            "domain": pair.get("domain"),
            "model_alias": pair.get("model_alias"),
            "source_id": pair.get("source_id"),
        }
        examples.append({**metadata, "text_role": "original", "label": 0, "label_name": "human", "text": pair["human_text"]})
        examples.append({**metadata, "text_role": "rewritten", "label": 1, "label_name": "ai", "text": pair["ai_text"]})
    return examples


def select_train_pairs(pairs: list[dict[str, Any]], ntrain: int, *, shuffle: bool, seed: int) -> list[dict[str, Any]]:
    if ntrain <= 0 or ntrain >= len(pairs):
        selected = list(pairs)
    else:
        selected = list(pairs[:ntrain])
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(selected)
    return selected


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) >= 2 else 0.5


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.05) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = np.where(fpr <= target_fpr)[0]
    return float(np.max(tpr[valid])) if len(valid) > 0 else 0.0


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1s = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    idx = int(np.argmax(f1s))
    return float(thresholds[idx]), float(f1s[idx])


def roc_optimal_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def evaluate_scores(y_true: np.ndarray, y_score: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    if threshold is None:
        threshold, _ = best_f1_threshold(y_true, y_score)
    pred = (y_score >= threshold).astype(int)
    return {
        "AUC": safe_auc(y_true, y_score),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "ACC": float(accuracy_score(y_true, pred)),
        "TPR@5%FPR": tpr_at_fpr(y_true, y_score, 0.05),
        "threshold": float(threshold),
    }


def filter_finite(
    examples: list[dict[str, Any]],
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    finite = np.isfinite(scores)
    kept_examples = [example for example, keep in zip(examples, finite.tolist()) if keep]
    return kept_examples, labels[finite], scores[finite]


def write_predictions(path: Path, examples: list[dict[str, Any]], scores: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for example, score in zip(examples, scores.tolist()):
            row = {
                **{k: v for k, v in example.items() if k != "text"},
                "repreguard_score": float(score),
                "ai_score": float(score),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_progress(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_one_experiment(
    *,
    train_file: Path,
    test_file: Path,
    output_dir: Path,
    args: argparse.Namespace,
    experiment_name: str | None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "repreguard_progress.json"

    train_records = load_jsonl(train_file)
    test_records = load_jsonl(test_file)
    all_train_pairs = paired_records(train_records)
    train_pairs = select_train_pairs(all_train_pairs, args.ntrain, shuffle=args.shuffle_train, seed=args.random_seed)
    if not train_pairs:
        raise ValueError(f"No complete original/rewritten train pairs found in {train_file}")

    train_examples = expand_selected_pairs(train_pairs)
    test_examples = expand_pair_records(test_records)
    if not test_examples:
        raise ValueError(f"No usable original/rewritten test examples found in {test_file}")

    common_progress: dict[str, Any] = {
        "experiment": experiment_name,
        "train_file": str(train_file),
        "test_file": str(test_file),
        "model_name_or_path": args.model_name_or_path,
        "num_train_pairs_available": len(all_train_pairs),
        "num_train_pairs_used": len(train_pairs),
        "num_train_texts_to_score": len(train_examples),
        "num_test_pairs": len(test_records),
        "num_test_texts_to_score": len(test_examples),
        "rep_token": float(args.rep_token),
        "max_length": int(args.max_length),
        "direction_method": args.direction_method,
    }
    write_progress(progress_path, {**common_progress, "stage": "loaded_data"})

    print(f"[*] Loading RepreGuard observer: {args.model_name_or_path}")
    print(f"[*] Training RepreGuard direction on {len(train_pairs)} pairs")
    detector = RepreGuardDetector(
        model_name_or_path=args.model_name_or_path,
        ntrain=args.ntrain,
        rep_token=args.rep_token,
        batch_size=args.batch_size,
        random_seed=args.random_seed,
        max_length=args.max_length,
        ai_weight=args.ai_weight,
        human_weight=args.human_weight,
        n_difference=args.n_difference,
        direction_method=args.direction_method,
        device_map=args.device_map,
        float32=args.float32,
    )
    detector.fit(train_pairs)
    write_progress(
        progress_path,
        {
            **common_progress,
            "stage": "direction_trained",
            "hidden_layers": detector.hidden_layers,
        },
    )

    train_labels = np.array([int(example["label"]) for example in train_examples], dtype=np.int64)
    test_labels = np.array([int(example["label"]) for example in test_examples], dtype=np.int64)
    train_scores = detector.score_examples(train_examples, desc=f"repreguard:train:{output_dir.name}")
    if not args.no_save_predictions:
        write_predictions(output_dir / "repreguard_train_predictions.raw.jsonl", train_examples, train_scores)
    write_progress(
        progress_path,
        {
            **common_progress,
            "stage": "train_scored",
            "hidden_layers": detector.hidden_layers,
            "num_train_scores": int(len(train_scores)),
        },
    )

    test_scores = detector.score_examples(test_examples, desc=f"repreguard:test:{output_dir.name}")
    if not args.no_save_predictions:
        write_predictions(output_dir / "repreguard_predictions.raw.jsonl", test_examples, test_scores)
    write_progress(
        progress_path,
        {
            **common_progress,
            "stage": "test_scored",
            "hidden_layers": detector.hidden_layers,
            "num_train_scores": int(len(train_scores)),
            "num_test_scores": int(len(test_scores)),
        },
    )

    train_examples, train_labels, train_scores = filter_finite(train_examples, train_labels, train_scores)
    test_examples, test_labels, test_scores = filter_finite(test_examples, test_labels, test_scores)

    train_threshold = roc_optimal_threshold(train_labels, train_scores)
    train_metrics = evaluate_scores(train_labels, train_scores, threshold=train_threshold)
    test_train_threshold_metrics = evaluate_scores(test_labels, test_scores, threshold=train_threshold)
    test_auto_metrics = evaluate_scores(test_labels, test_scores)

    result: dict[str, Any] = {
        "experiment": experiment_name,
        "train_file": str(train_file),
        "test_file": str(test_file),
        "model_name_or_path": args.model_name_or_path,
        "num_train_pairs_available": len(all_train_pairs),
        "num_train_pairs_used": len(train_pairs),
        "num_train_texts_scored": len(train_examples),
        "num_test_pairs": len(test_records),
        "num_test_texts_scored": len(test_examples),
        "score_direction": "larger repreguard_score means more AI-like",
        "rep_token": float(args.rep_token),
        "hidden_layers": detector.hidden_layers,
        "max_length": int(args.max_length),
        "direction_method": args.direction_method,
        "train_threshold_source": "train ROC Youden J",
        "train_metrics": train_metrics,
        "train_threshold_metrics": test_train_threshold_metrics,
        "optimal_threshold_metrics": test_auto_metrics,
    }

    result_path = output_dir / "repreguard_result.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not args.no_save_predictions:
        write_predictions(output_dir / "repreguard_train_predictions.jsonl", train_examples, train_scores)
        write_predictions(output_dir / "repreguard_predictions.jsonl", test_examples, test_scores)

    write_progress(progress_path, {**result, "stage": "completed"})

    print(
        f"[*] TEST  -> AUC {test_auto_metrics['AUC']:.4f} | "
        f"F1 {test_auto_metrics['F1']:.4f} | ACC {test_auto_metrics['ACC']:.4f} | "
        f"TPR@5%FPR {test_auto_metrics['TPR@5%FPR']:.4f}"
    )
    print("[*] Using train-selected RepreGuard threshold")
    print(
        f"[*] TEST  -> AUC {test_train_threshold_metrics['AUC']:.4f} | "
        f"F1 {test_train_threshold_metrics['F1']:.4f} | ACC {test_train_threshold_metrics['ACC']:.4f} | "
        f"TPR@5%FPR {test_train_threshold_metrics['TPR@5%FPR']:.4f}"
    )
    print(f"[*] Result: {result_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=Path, default=None, help="Direct path to train.jsonl.")
    parser.add_argument("--test-file", type=Path, default=None, help="Direct path to test.jsonl.")
    parser.add_argument("--experiment", type=str, default=None, help="Composed experiment name or directory.")
    parser.add_argument("--composed-dir", type=Path, default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument("--model-name-or-path", type=str, default=DEFAULT_MODEL_NAME_OR_PATH)
    parser.add_argument("--ntrain", type=int, default=512, help="Number of train pairs used to learn the direction; <=0 uses all.")
    parser.add_argument("--rep-token", type=float, default=0.1, help="RepreGuard direction token setting; original main uses 0.1.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=0, help="Tokenizer truncation length; <=0 matches original RepreGuard with no truncation.")
    parser.add_argument("--random-seed", type=int, default=2025)
    parser.add_argument("--ai-weight", type=float, default=1.0)
    parser.add_argument("--human-weight", type=float, default=1.0)
    parser.add_argument("--n-difference", type=int, default=1)
    parser.add_argument("--direction-method", type=str, default="pca")
    parser.add_argument("--device-map", type=str, default="auto")
    parser.add_argument("--float32", action="store_true", help="Compatibility flag; the adapter now follows original RepreGuard model loading by default.")
    parser.add_argument("--shuffle-train", action="store_true", help="Shuffle selected train pairs after taking ntrain.")
    parser.add_argument("--no-save-predictions", action="store_true")
    args = parser.parse_args()

    experiment_dir: Path | None = None
    experiment_name: str | None = None
    train_file = args.train_file
    test_file = args.test_file
    if args.experiment is not None:
        experiment_dir = resolve_experiment_dir(args.experiment, args.composed_dir)
        experiment_name = experiment_dir.name
        train_file = experiment_dir / "train.jsonl"
        test_file = experiment_dir / "test.jsonl"

    if train_file is None or test_file is None:
        raise ValueError("Provide either --experiment or both --train-file and --test-file.")
    if not train_file.exists():
        raise FileNotFoundError(f"Missing train file: {train_file}")
    if not test_file.exists():
        raise FileNotFoundError(f"Missing test file: {test_file}")

    output_dir = infer_output_dir(test_file, args.output_root, experiment_dir)
    run_one_experiment(
        train_file=train_file,
        test_file=test_file,
        output_dir=output_dir,
        args=args,
        experiment_name=experiment_name,
    )


if __name__ == "__main__":
    main()
