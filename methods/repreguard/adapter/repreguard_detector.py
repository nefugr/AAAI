"""RepreGuard core adapter for benchmark pair-format tasks.

This file keeps the original RepreGuard representation-reading mechanism:
learn a PCA direction from AI-vs-human hidden-state differences, orient the
direction with pair labels, and score texts by averaged signed token/layer
projection scores.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, set_seed


SOURCE_REPREGUARD_DIR = Path(__file__).resolve().parent / "RepreGuard"
if str(SOURCE_REPREGUARD_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_REPREGUARD_DIR))

from repe import repe_pipeline_registry  # noqa: E402


class TextDataset(Dataset):
    """Tiny string dataset for Hugging Face pipeline batching."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]


class RepreGuardDetector:
    """Train and apply the RepreGuard representation-direction detector."""

    def __init__(
        self,
        *,
        model_name_or_path: str,
        ntrain: int = 512,
        rep_token: float = 0.1,
        batch_size: int = 8,
        random_seed: int = 2025,
        max_length: int = 0,
        ai_weight: float = 1.0,
        human_weight: float = 1.0,
        n_difference: int = 1,
        direction_method: str = "pca",
        device_map: str = "auto",
        float32: bool = False,
    ) -> None:
        set_seed(random_seed)
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)

        repe_pipeline_registry()

        self.model_name_or_path = model_name_or_path
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, device_map=device_map)
        self.model.eval()
        architectures = getattr(self.model.config, "architectures", None) or []
        use_fast_tokenizer = "LlamaForCausalLM" not in architectures
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            use_fast=use_fast_tokenizer,
            padding_side="left",
            legacy=False,
        )
        self.tokenizer.pad_token_id = 0

        self.rep_reading_pipeline = pipeline("rep-reading", model=self.model, tokenizer=self.tokenizer)
        device_map_summary = getattr(self.model, "hf_device_map", None)
        if device_map_summary is not None:
            print(f"[*] RepreGuard model device_map: {device_map_summary}")
        else:
            try:
                print(f"[*] RepreGuard first parameter device: {next(self.model.parameters()).device}")
            except StopIteration:
                pass
        self.ntrain = ntrain
        self.rep_token = rep_token
        self.batch_size = batch_size
        self.random_seed = random_seed
        self.max_length = max_length
        self.ai_weight = ai_weight
        self.human_weight = human_weight
        self.n_difference = n_difference
        self.direction_method = direction_method
        self.hidden_layers = list(range(-1, -self.model.config.num_hidden_layers, -1))
        self.rep_reader = None

    def _tokenizer_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.max_length > 0:
            kwargs.update({"truncation": True, "max_length": self.max_length})
        return kwargs

    def _canonicalize_text(self, text: str) -> str:
        tokens = self.tokenizer.tokenize(text)
        return self.tokenizer.convert_tokens_to_string(tokens)

    def build_direction_dataset(self, pairs: list[dict[str, Any]]) -> dict[str, Any]:
        """Build RepreGuard's shuffled two-choice direction-learning dataset."""
        rng = random.Random(self.random_seed)
        train_data: list[list[str]] = []
        train_labels: list[list[bool]] = []

        for pair in pairs:
            ai_text = self._canonicalize_text(str(pair["ai_text"]))
            human_text = self._canonicalize_text(str(pair["human_text"]))
            choices = [ai_text, human_text]
            true_ai = choices[0]
            rng.shuffle(choices)
            train_data.append(choices)
            train_labels.append([choice == true_ai for choice in choices])

        return {
            "data": np.concatenate(train_data).tolist() if train_data else [],
            "labels": train_labels,
        }

    def fit(self, pairs: list[dict[str, Any]]) -> None:
        if not pairs:
            raise ValueError("RepreGuard requires at least one train pair.")

        dataset = self.build_direction_dataset(pairs)
        self.rep_reader = self.rep_reading_pipeline.get_directions(
            dataset["data"],
            rep_token=self.rep_token,
            hidden_layers=self.hidden_layers,
            n_difference=self.n_difference,
            train_labels=dataset["labels"],
            direction_method=self.direction_method,
            batch_size=self.batch_size,
            ai_weight=self.ai_weight,
            human_weight=self.human_weight,
            **self._tokenizer_kwargs(),
        )

    def _score_pipeline_output(self, output: dict[int, Any]) -> float:
        """Match original RepreGuard process_data() token/layer averaging."""
        all_token_scores: list[list[float]] = []
        num_tokens = len(output[-1][0])
        for token_idx in range(1, num_tokens, 1):
            token_scores = []
            for layer in self.hidden_layers:
                token_score_in_layer = output[layer][0][token_idx] * self.rep_reader.direction_signs[layer][0]
                token_scores.append(float(token_score_in_layer))
            all_token_scores.append(token_scores)

        return float(np.mean(all_token_scores))

    def score_text(self, text: str) -> float:
        if self.rep_reader is None:
            raise RuntimeError("Call fit() before score_text().")

        output = self.rep_reading_pipeline(
            [text],
            rep_reader=self.rep_reader,
            rep_token=0,
            hidden_layers=self.hidden_layers,
            **self._tokenizer_kwargs(),
        )[0]
        return self._score_pipeline_output(output)

    def score_examples(self, examples: list[dict[str, Any]], *, desc: str = "repreguard") -> np.ndarray:
        if self.rep_reader is None:
            raise RuntimeError("Call fit() before score_examples().")

        dataset = TextDataset([str(example["text"]) for example in examples])
        outputs = self.rep_reading_pipeline(
            dataset,
            rep_reader=self.rep_reader,
            rep_token=0,
            hidden_layers=self.hidden_layers,
            batch_size=self.batch_size,
            **self._tokenizer_kwargs(),
        )
        scores = [self._score_pipeline_output(output) for output in tqdm(outputs, total=len(dataset), desc=desc)]
        return np.asarray(scores, dtype=np.float64)
