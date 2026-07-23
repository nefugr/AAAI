#!/usr/bin/env python
"""Score ImBD once per attack and emit all requested attack-task score files."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]


def load_reusable_scores(texts: dict[str, float | None], path: Path) -> None:
    if not path.exists():
        return
    for line in path.open():
        row = json.loads(line)
        if row["text"] in texts:
            texts[row["text"]] = float(row["score"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    tasks = [task for task in args.tasks.split(",") if task]
    attack_root = BENCH / "results" / "attack" / args.attack / "imbd"
    attack_root.mkdir(parents=True, exist_ok=True)
    cache_path = attack_root / "_text_scores.jsonl"

    texts: dict[str, float | None] = {}
    task_rows: dict[str, list[tuple[str, int]]] = {}
    for task in tasks:
        rows: list[tuple[str, int]] = []
        test_path = BENCH / "data" / "composed_attack" / args.attack / task / "test.jsonl"
        for line in test_path.open():
            pair = json.loads(line)
            for field, label in (("original", 0), ("rewritten", 1)):
                text = pair.get(field)
                if text:
                    texts.setdefault(text, None)
                    rows.append((text, label))
        task_rows[task] = rows

    # Human texts and unchanged attacks can reuse main-benchmark ImBD scores.
    for clean_cache in sorted((BENCH / "results" / "raw_scores" / "imbd").glob("_text_scores*.jsonl")):
        load_reusable_scores(texts, clean_cache)
    load_reusable_scores(texts, cache_path)
    todo = [text for text, score in texts.items() if score is None]
    print(f"[imbd/{args.attack}] {len(texts)} unique texts, {len(todo)} remaining", flush=True)

    if todo:
        sys.path.insert(0, str(HERE))
        from imbd_detector import ImBDDetector

        detector = ImBDDetector()
        started = time.time()
        with cache_path.open("a") as cache:
            for index, text in enumerate(todo, 1):
                try:
                    score = detector.compute_score(text)
                except Exception as exc:
                    print(f"[imbd] score failure: {exc!r}", flush=True)
                    score = float("nan")
                texts[text] = score
                cache.write(json.dumps({"text": text, "score": score}, ensure_ascii=False) + "\n")
                if index % 100 == 0:
                    cache.flush()
                    print(f"[imbd/{args.attack}] {index}/{len(todo)} ({time.time()-started:.0f}s)", flush=True)

    for task, rows in task_rows.items():
        out_dir = attack_root / task
        out_dir.mkdir(parents=True, exist_ok=True)
        clean_train = BENCH / "results" / "raw_scores" / "imbd" / task / "train_scores.jsonl"
        shutil.copyfile(clean_train, out_dir / "train_scores.jsonl")
        with (out_dir / "test_scores.jsonl").open("w") as output:
            for text, label in rows:
                output.write(json.dumps({"score": texts[text], "label": label}) + "\n")
    print(f"[IMBD_ATTACK_DONE] {args.attack}: {len(tasks)} tasks", flush=True)


if __name__ == "__main__":
    main()
