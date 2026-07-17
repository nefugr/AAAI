"""Train and evaluate a RoBERTa detector on benchmark composed tasks.

This adapts /ssd/guorui/DetectRL/Detectors/train_roberta.py to the benchmark pair
format. Each JSONL pair is expanded into:

    original  -> human label 0
    rewritten -> llm label 1

Metrics keep DetectRL's score direction: score = -P(human), so larger scores
mean "more likely LLM". The output also includes TPR@5%FPR to match the
structural detector summaries.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


DEFAULT_MODEL_NAME = "roberta-base"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if raw:
                records.append(json.loads(raw))
    return records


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
            examples.append({**metadata, "text_role": "rewritten", "label": 1, "label_name": "llm", "text": rewritten})
    return examples


def split_train_valid(examples: list[dict[str, Any]], valid_ratio: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Match DetectRL's class-wise 80/20 train/valid split, with deterministic shuffle."""
    rng = random.Random(seed)
    human = [example for example in examples if int(example["label"]) == 0]
    llm = [example for example in examples if int(example["label"]) == 1]
    rng.shuffle(human)
    rng.shuffle(llm)
    human_train_size = int(len(human) * (1.0 - valid_ratio))
    llm_train_size = int(len(llm) * (1.0 - valid_ratio))
    train_data = human[:human_train_size] + llm[:llm_train_size]
    valid_data = human[human_train_size:] + llm[llm_train_size:]
    rng.shuffle(train_data)
    rng.shuffle(valid_data)
    return train_data, valid_data


class TextDataset(Dataset):
    def __init__(self, examples: list[dict[str, Any]], tokenizer: Any, max_length: int) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.examples[idx]
        inputs = self.tokenizer(
            row["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
        )
        inputs["labels"] = int(row["label"])
        return inputs


def compute_trainer_metrics(eval_pred: Any) -> dict[str, float]:
    predictions, labels = eval_pred
    preds = predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="micro",
        zero_division=0,
    )
    acc = accuracy_score(labels, preds)
    return {
        "accuracy": float(acc),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
    }


class EvalLoggingCallback(TrainerCallback):
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path

    def on_evaluate(self, args: TrainingArguments, state: Any, control: Any, metrics: dict[str, float], **kwargs: Any) -> None:
        epoch = state.epoch if state.epoch is not None else 0
        line = (
            f"Epoch: {epoch:.2f} - "
            f"Accuracy: {metrics.get('eval_accuracy', 0.0):.4f}, "
            f"F1: {metrics.get('eval_f1', 0.0):.4f}, "
            f"Precision: {metrics.get('eval_precision', 0.0):.4f}, "
            f"Recall: {metrics.get('eval_recall', 0.0):.4f}"
        )
        print(line)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) >= 2 else 0.5


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.05) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = np.where(fpr <= target_fpr)[0]
    return float(np.max(tpr[valid])) if len(valid) > 0 else 0.0


def roc_optimal_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """DetectRL-style optimal threshold from Youden's J statistic."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    optimal_idx = int(np.argmax(tpr - fpr))
    return float(thresholds[optimal_idx])


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1s = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    idx = int(np.argmax(f1s))
    return float(thresholds[idx]), float(f1s[idx])


def evaluate_scores(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (y_score >= threshold).astype(int)
    return {
        "AUC": safe_auc(y_true, y_score),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "ACC": float(accuracy_score(y_true, pred)),
        "TPR@5%FPR": tpr_at_fpr(y_true, y_score, 0.05),
        "threshold": float(threshold),
    }


def detectrl_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    """DetectRL-style reporting fields, but using the caller-provided threshold."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    predictions = (y_score >= threshold).astype(int)
    conf_matrix = confusion_matrix(y_true, predictions)
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)
    accuracy = accuracy_score(y_true, predictions)
    tpr_at_fpr_0_01 = np.interp(0.01 / 100, fpr, tpr) if len(np.unique(y_true)) >= 2 else 0.0
    return {
        "roc_auc": safe_auc(y_true, y_score),
        "optimal_threshold": float(threshold),
        "conf_matrix": conf_matrix.tolist(),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "tpr_at_fpr_0_01": float(tpr_at_fpr_0_01),
        "TPR@5%FPR": tpr_at_fpr(y_true, y_score, 0.05),
    }


def collect_scores(
    *,
    model: AutoModelForSequenceClassification,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    device: str,
    batch_size: int,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    labels: list[int] = []
    scores: list[float] = []
    prediction_rows: list[dict[str, Any]] = []

    model.eval()
    with torch.no_grad():
        for start in tqdm(range(0, len(examples), batch_size), desc="roberta:test"):
            batch = examples[start : start + batch_size]
            texts = [row["text"] for row in batch]
            tokenized = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            probs = model(**tokenized).logits.softmax(-1).detach().cpu().numpy()
            human_probs = probs[:, 0].astype(float).tolist()
            llm_probs = probs[:, 1].astype(float).tolist()

            for row, human_prob, llm_prob in zip(batch, human_probs, llm_probs):
                labels.append(int(row["label"]))
                scores.append(llm_prob)
                prediction_rows.append(
                    {
                        **{k: v for k, v in row.items() if k != "text"},
                        "p_human": human_prob,
                        "p_llm": llm_prob,
                        "ai_score": llm_prob,
                    }
                )
    return np.array(labels, dtype=np.int64), np.array(scores, dtype=np.float64), prediction_rows


def evaluate_model(
    *,
    model: AutoModelForSequenceClassification,
    tokenizer: Any,
    train_examples: list[dict[str, Any]],
    test_examples: list[dict[str, Any]],
    device: str,
    batch_size: int,
    max_length: int,
    output_dir: Path,
    save_predictions: bool,
) -> dict[str, Any]:
    train_labels, train_scores, _ = collect_scores(
        model=model,
        tokenizer=tokenizer,
        examples=train_examples,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )
    test_labels, test_scores, prediction_rows = collect_scores(
        model=model,
        tokenizer=tokenizer,
        examples=test_examples,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )

    train_finite = np.isfinite(train_scores)
    test_finite = np.isfinite(test_scores)
    train_labels, train_scores = train_labels[train_finite], train_scores[train_finite]
    test_labels, test_scores = test_labels[test_finite], test_scores[test_finite]
    prediction_rows = [row for row, keep in zip(prediction_rows, test_finite.tolist()) if keep]

    optimal_threshold = roc_optimal_threshold(test_labels, test_scores)
    train_threshold = roc_optimal_threshold(train_labels, train_scores)
    train_best_f1_threshold_value, _ = best_f1_threshold(train_labels, train_scores)

    optimal_metrics = evaluate_scores(test_labels, test_scores, optimal_threshold)
    train_threshold_metrics = evaluate_scores(test_labels, test_scores, train_threshold)
    train_best_f1_metrics = evaluate_scores(test_labels, test_scores, train_best_f1_threshold_value)

    output_dir.mkdir(parents=True, exist_ok=True)
    if save_predictions:
        pred_path = output_dir / "roberta_predictions.jsonl"
        with pred_path.open("w", encoding="utf-8") as handle:
            for row in prediction_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        # also dump per-sample TRAIN scores (for the benchmark's uniform train-threshold F1)
        with (output_dir / "roberta_train_predictions.jsonl").open("w", encoding="utf-8") as handle:
            for s, l in zip(train_scores.tolist(), train_labels.tolist()):
                handle.write(json.dumps({"ai_score": float(s), "label": int(l)}) + "\n")

    return {
        "num_train_texts": len(train_labels),
        "num_test_texts": len(test_labels),
        "score_direction": "ai_score = P(llm)",
        "optimal_threshold_metrics": optimal_metrics,
        "train_threshold_metrics": train_threshold_metrics,
        "train_best_f1_threshold_metrics": train_best_f1_metrics,
        "thresholds": {
            "test_optimal_threshold": float(optimal_threshold),
            "train_optimal_threshold": float(train_threshold),
            "train_best_f1_threshold": float(train_best_f1_threshold_value),
        },
        "detectrl_like_optimal_metrics": detectrl_metrics(test_labels, test_scores, optimal_threshold),
    }


def training_arguments_kwargs(args: argparse.Namespace, trainer_output_dir: Path) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "output_dir": str(trainer_output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "learning_rate": args.learning_rate,
        "save_strategy": "epoch",
        "seed": args.seed,
        "save_total_limit": 1,
        "do_train": True,
        "do_eval": True,
        "logging_steps": args.logging_steps,
        "report_to": [],
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
    }
    sig = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in sig.parameters:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    if args.fp16:
        kwargs["fp16"] = True
    return kwargs


def resolve_experiment_dir(input_value: str, composed_dir: Path) -> Path:
    candidate = Path(input_value)
    if candidate.is_dir():
        return candidate
    return composed_dir / input_value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--test-file", type=Path, default=None)
    parser.add_argument("--experiment", type=str, default=None, help="Composed experiment name or directory.")
    parser.add_argument("--composed-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--model-dir", type=Path, default=None, help="Use a pre-trained model directory instead of the local output model path.")
    parser.add_argument("--model-source-experiment", type=str, default=None, help="Optional metadata for which experiment produced the reused model.")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--valid-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--no-save-predictions", action="store_true")
    args = parser.parse_args()

    if args.experiment is None and (args.train_file is None or args.test_file is None):
        raise ValueError("Provide --experiment, or both --train-file and --test-file.")

    experiment_dir: Path | None = None
    train_file = args.train_file
    test_file = args.test_file
    if args.experiment is not None:
        experiment_dir = resolve_experiment_dir(args.experiment, args.composed_dir)
        train_file = experiment_dir / "train.jsonl"
        test_file = experiment_dir / "test.jsonl"
    assert train_file is not None
    assert test_file is not None
    if not train_file.exists():
        raise FileNotFoundError(f"Missing train file: {train_file}")
    if not test_file.exists():
        raise FileNotFoundError(f"Missing test file: {test_file}")

    set_seed(args.seed)
    experiment_name = experiment_dir.name if experiment_dir is not None else test_file.parent.name
    output_dir = args.output_root / experiment_name
    local_model_dir = output_dir / "model"
    model_dir = args.model_dir if args.model_dir is not None else local_model_dir
    trainer_output_dir = output_dir / "trainer_checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_examples = expand_pair_records(load_jsonl(train_file))
    test_examples = expand_pair_records(load_jsonl(test_file))
    if not train_examples or not test_examples:
        raise ValueError("No usable original/rewritten examples found.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    fit_texts: int | None = None
    validation_texts: int | None = None
    if args.mode == "train":
        train_data, valid_data = split_train_valid(train_examples, args.valid_ratio, args.seed)
        fit_texts = len(train_data)
        validation_texts = len(valid_data)
        print(f"Training data size: {len(train_data)}")
        print(f"Validation data size: {len(valid_data)}")
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
        train_dataset = TextDataset(train_data, tokenizer, args.max_length)
        valid_dataset = TextDataset(valid_data, tokenizer, args.max_length)
        eval_log_path = output_dir / "eval_result.txt"
        eval_log_path.write_text("", encoding="utf-8")
        training_args = TrainingArguments(**training_arguments_kwargs(args, trainer_output_dir))
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=valid_dataset,
            compute_metrics=compute_trainer_metrics,
            callbacks=[EvalLoggingCallback(eval_log_path)],
        )
        trainer.train()
        eval_result = trainer.evaluate()
        trainer.save_model(local_model_dir)
        tokenizer.save_pretrained(local_model_dir)
        (output_dir / "eval_result.json").write_text(
            json.dumps(eval_result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        if not model_dir.exists():
            raise FileNotFoundError(f"Missing trained model directory for eval mode: {model_dir}")

    # Evaluate with the saved model/tokenizer pair so inference exactly matches
    # the trained artifact even if the base model alias later changes.
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(args.device)
    test_result = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        train_examples=train_examples,
        test_examples=test_examples,
        device=args.device,
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
        output_dir=output_dir,
        save_predictions=not args.no_save_predictions,
    )

    result: dict[str, Any] = {
        "experiment": experiment_name,
        "train_file": str(train_file),
        "test_file": str(test_file),
        "model_name": args.model_name,
        "model_dir": str(model_dir),
        "local_model_dir": str(local_model_dir),
        "model_source_experiment": args.model_source_experiment or experiment_name,
        "reused_model": str(model_dir.resolve()) != str(local_model_dir.resolve()),
        "train_pairs": len(load_jsonl(train_file)),
        "test_pairs": len(load_jsonl(test_file)),
        "train_texts": len(train_examples),
        "fit_texts": fit_texts,
        "validation_texts": validation_texts,
        "test_texts": len(test_examples),
        **test_result,
    }
    result_path = output_dir / "roberta_result.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    optimal_metrics = test_result["optimal_threshold_metrics"]
    train_metrics = test_result["train_threshold_metrics"]
    print(
        f"[*] TEST(optimal) -> AUC {optimal_metrics['AUC']:.4f} | "
        f"F1 {optimal_metrics['F1']:.4f} | ACC {optimal_metrics['ACC']:.4f} | "
        f"TPR@5%FPR {optimal_metrics['TPR@5%FPR']:.4f}"
    )
    print(
        f"[*] TEST(train-threshold) -> AUC {train_metrics['AUC']:.4f} | "
        f"F1 {train_metrics['F1']:.4f} | ACC {train_metrics['ACC']:.4f} | "
        f"TPR@5%FPR {train_metrics['TPR@5%FPR']:.4f}"
    )
    print(f"[*] Result: {result_path}")


if __name__ == "__main__":
    main()
