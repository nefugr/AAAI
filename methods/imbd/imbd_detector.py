"""Faithful ImBD inference wrapper for the benchmark.

The Style Preference Optimization (SPO) discrepancy is imported from the vendored
upstream implementation. Model weights remain external: a GPT-Neo-2.7B base model plus
the official ``xyzhu1225/ImBD-inference`` LoRA adapter.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
UPSTREAM = HERE / "upstream"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

from spo import get_sampling_discrepancy_analytic  # noqa: E402


UPSTREAM_COMMIT = "ef0ad54b84989c7a5ef7d119dd40d93ce0675db4"
ADAPTER_REVISION = "d35e7b6e7dae6e42edcdd34c3a8f633860e2df02"
DEFAULT_BASE_MODEL = "EleutherAI/gpt-neo-2.7B"
DEFAULT_ADAPTER = BENCH / "models" / "ImBD-inference"


class ImBDDetector:
    """Score text with the official ImBD LoRA and SPO discrepancy."""

    def __init__(
        self,
        base_model: str | None = None,
        adapter_path: str | None = None,
        device: str = "cuda",
    ) -> None:
        base_model = base_model or os.environ.get("IMBD_BASE_MODEL", DEFAULT_BASE_MODEL)
        adapter_path = adapter_path or os.environ.get("IMBD_ADAPTER", str(DEFAULT_ADAPTER))
        local_only = os.environ.get("IMBD_LOCAL_ONLY", "1") != "0"

        if not Path(adapter_path).is_dir():
            raise FileNotFoundError(
                f"ImBD adapter not found at {adapter_path}. Download "
                "xyzhu1225/ImBD-inference or set IMBD_ADAPTER."
            )

        self.device = torch.device(device)
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            local_files_only=local_only,
            low_cpu_mem_usage=True,
        )
        self.model = PeftModel.from_pretrained(
            base,
            adapter_path,
            local_files_only=True,
        ).to(self.device)
        self.model.eval()

        # The released tokenizer.json needs a newer tokenizers parser than some benchmark
        # environments provide. The slow tokenizer reads the same released vocab/merges.
        self.tokenizer = AutoTokenizer.from_pretrained(
            adapter_path,
            use_fast=False,
            local_files_only=True,
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def compute_score(self, text: str) -> float:
        tokenized = self.tokenizer(
            text,
            truncation=True,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.device)
        labels = tokenized.input_ids[:, 1:]
        with torch.no_grad():
            logits = self.model(**tokenized).logits[:, :-1]
            criterion, _ = get_sampling_discrepancy_analytic(logits, logits, labels)
        return float(criterion.item())  # upstream convention: higher = more machine-like
