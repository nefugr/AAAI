"""LastDE++ detector (self-contained in the benchmark)."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


LASTDE_SOURCE_DIR = Path(__file__).resolve().parent
if str(LASTDE_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(LASTDE_SOURCE_DIR))

from scoring_methods import fastMDE  # noqa: E402


DEFAULT_GPTJ_MODEL = (
    "/ssd/guorui/.cache/huggingface/hub/models--EleutherAI--gpt-j-6B/"
    "snapshots/47e169305d2e8376be1d31e765533382721b2cc1"
)
DEFAULT_GPT_NEO_MODEL = (
    "/ssd/guorui/.cache/huggingface/hub/models--EleutherAI--gpt-neo-2.7B/"
    "snapshots/e24fa291132763e59f4a5422741b424fb5d59056"
)
DEFAULT_FALCON_MODEL = (
    "/ssd/guorui/.cache/huggingface/hub/models--tiiuae--falcon-7b/"
    "snapshots/ec89142b67d748a1865ea4451372db8313ada0d8"
)
DEFAULT_SCORING_MODEL = DEFAULT_GPTJ_MODEL
DEFAULT_REFERENCE_MODEL = DEFAULT_GPTJ_MODEL
DEFAULT_CACHE_DIR = "/ssd/guorui/.cache/huggingface"

DEVICE_1 = "cuda:0" if torch.cuda.is_available() else "cpu"
DEVICE_2 = "cuda:1" if torch.cuda.device_count() > 1 else DEVICE_1

huggingface_config = {
    "TOKEN": os.environ.get("HF_TOKEN", None),
}

MODEL_ALIASES = {
    "gptj_6b": DEFAULT_GPTJ_MODEL,
    "gpt-j-6B": DEFAULT_GPTJ_MODEL,
    "gpt-j-6b": DEFAULT_GPTJ_MODEL,
    "EleutherAI/gpt-j-6B": DEFAULT_GPTJ_MODEL,
    "gptneo_2.7b": DEFAULT_GPT_NEO_MODEL,
    "gpt-neo-2.7B": DEFAULT_GPT_NEO_MODEL,
    "EleutherAI/gpt-neo-2.7B": DEFAULT_GPT_NEO_MODEL,
    "falcon_7b": DEFAULT_FALCON_MODEL,
    "falcon-7b": DEFAULT_FALCON_MODEL,
    "tiiuae/falcon-7b": DEFAULT_FALCON_MODEL,
}


def resolve_model_name_or_path(model_name_or_path: str) -> str:
    return MODEL_ALIASES.get(model_name_or_path, model_name_or_path)


def load_tokenizer(model_name_or_path: str) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_name_or_path(model_name_or_path),
        padding_side="right",
        token=huggingface_config["TOKEN"],
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_name_or_path: str, *, device: str, use_float16: bool) -> Any:
    dtype = torch.float16 if use_float16 and device != "cpu" else torch.float32
    return AutoModelForCausalLM.from_pretrained(
        resolve_model_name_or_path(model_name_or_path),
        device_map={"": device},
        trust_remote_code=True,
        torch_dtype=dtype,
        token=huggingface_config["TOKEN"],
    )


def get_likelihood_sequence(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    labels = labels.unsqueeze(-1) if labels.ndim == logits.ndim - 1 else labels
    lprobs = F.log_softmax(logits, dim=-1)
    return lprobs.gather(dim=-1, index=labels)


def get_samples(logits: torch.Tensor, nsamples: int) -> torch.Tensor:
    assert logits.shape[0] == 1
    lprobs = F.log_softmax(logits, dim=-1)
    distrib = torch.distributions.categorical.Categorical(logits=lprobs)
    return distrib.sample([nsamples]).permute([1, 2, 0])


def get_lastde_from_log_likelihood(
    log_likelihood: torch.Tensor,
    *,
    embed_size: int,
    epsilon_multiplier: float,
    tau_prime: int,
) -> torch.Tensor:
    token_count = int(log_likelihood.shape[1])
    if token_count < embed_size + tau_prime:
        return torch.full(
            log_likelihood.mean(dim=1).shape,
            float("nan"),
            device=log_likelihood.device,
            dtype=log_likelihood.dtype,
        )

    epsilon = max(2, int(epsilon_multiplier * token_count))
    mean_log_likelihood = log_likelihood.mean(dim=1)
    aggregate_mde = fastMDE.get_tau_multiscale_DE(
        ori_data=log_likelihood,
        embed_size=embed_size,
        epsilon=epsilon,
        tau_prime=tau_prime,
    )
    return mean_log_likelihood / aggregate_mde


class LastDEDetector:
    def __init__(
        self,
        *,
        method: str = "lastde_doubleplus",
        scoring_model_name: str = DEFAULT_SCORING_MODEL,
        reference_model_name: str = DEFAULT_REFERENCE_MODEL,
        device: str = "cuda",
        cache_dir: str = DEFAULT_CACHE_DIR,
        max_length: int = 0,
        use_float16: bool = True,
        embed_size: int | None = None,
        epsilon: float | None = None,
        tau_prime: int | None = None,
        n_samples: int = 100,
        seed: int = 0,
    ) -> None:
        if method not in {"lastde", "lastde_doubleplus"}:
            raise ValueError("method must be either 'lastde' or 'lastde_doubleplus'.")

        if method == "lastde":
            embed_size = 3 if embed_size is None else embed_size
            epsilon = 10.0 if epsilon is None else epsilon
            tau_prime = 5 if tau_prime is None else tau_prime
        else:
            embed_size = 4 if embed_size is None else embed_size
            epsilon = 8.0 if epsilon is None else epsilon
            tau_prime = 15 if tau_prime is None else tau_prime

        self.method = method
        self.scoring_model_name = scoring_model_name
        self.reference_model_name = reference_model_name
        self.scoring_device = DEVICE_1 if device == "cuda" else device
        self.reference_device = DEVICE_2 if device == "cuda" else device
        self.cache_dir = cache_dir
        self.max_length = max_length
        self.use_float16 = use_float16
        self.embed_size = embed_size
        self.epsilon = epsilon
        self.tau_prime = tau_prime
        self.n_samples = n_samples
        self.seed = seed

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.scoring_tokenizer = load_tokenizer(scoring_model_name)
        self.scoring_model = load_model(
            scoring_model_name,
            device=self.scoring_device,
            use_float16=use_float16,
        )
        self.scoring_model.eval()

        if resolve_model_name_or_path(reference_model_name) == resolve_model_name_or_path(scoring_model_name):
            self.reference_tokenizer = self.scoring_tokenizer
            self.reference_model = self.scoring_model
            self.reference_device = self.scoring_device
        elif method == "lastde_doubleplus":
            self.reference_tokenizer = load_tokenizer(reference_model_name)
            self.reference_model = load_model(
                reference_model_name,
                device=self.reference_device,
                use_float16=use_float16,
            )
            self.reference_model.eval()
        else:
            self.reference_tokenizer = self.scoring_tokenizer
            self.reference_model = self.scoring_model
            self.reference_device = self.scoring_device

    def _tokenize(self, tokenizer: Any, text: str, device: str) -> Any:
        kwargs: dict[str, Any] = {
            "truncation": self.max_length > 0,
            "return_tensors": "pt",
            "padding": True,
            "return_token_type_ids": False,
        }
        if self.max_length > 0:
            kwargs["max_length"] = self.max_length
        return tokenizer(text, **kwargs).to(device)

    def _lastde_score_from_logits(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        log_likelihood = get_likelihood_sequence(logits, labels)
        lastde = get_lastde_from_log_likelihood(
            log_likelihood,
            embed_size=self.embed_size,
            epsilon_multiplier=self.epsilon,
            tau_prime=self.tau_prime,
        )
        return float(lastde.squeeze().item())

    def _lastde_doubleplus_score(self, logits_score: torch.Tensor, logits_ref: torch.Tensor, labels: torch.Tensor) -> float:
        if logits_ref.size(-1) != logits_score.size(-1):
            vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
            logits_ref = logits_ref[:, :, :vocab_size]
            logits_score = logits_score[:, :, :vocab_size]

        samples = get_samples(logits_ref, self.n_samples)
        log_likelihood_x = get_likelihood_sequence(logits_score, labels)
        log_likelihood_x_tilde = get_likelihood_sequence(logits_score, samples)
        lastde_x = get_lastde_from_log_likelihood(
            log_likelihood_x,
            embed_size=self.embed_size,
            epsilon_multiplier=self.epsilon,
            tau_prime=self.tau_prime,
        )
        sampled_lastde = get_lastde_from_log_likelihood(
            log_likelihood_x_tilde,
            embed_size=self.embed_size,
            epsilon_multiplier=self.epsilon,
            tau_prime=self.tau_prime,
        )
        sigma = sampled_lastde.std()
        if not torch.isfinite(sigma) or float(sigma.item()) == 0.0:
            return float("nan")
        discrepancy = (lastde_x - sampled_lastde.mean()) / sigma
        return float(discrepancy.squeeze().item())

    def compute_score(self, text: str) -> dict[str, float | int]:
        tokenized = self._tokenize(self.scoring_tokenizer, text, self.scoring_device)
        labels = tokenized.input_ids[:, 1:]
        ntokens = int(labels.size(1))
        if ntokens <= 0:
            score_key = f"{self.method}_score"
            return {
                "ai_score": float("nan"),
                "lastde_score": float("nan"),
                score_key: float("nan"),
                "ntokens": 0,
            }

        with torch.no_grad():
            logits_score = self.scoring_model(**tokenized).logits[:, :-1]
            if self.method == "lastde":
                score = self._lastde_score_from_logits(logits_score, labels)
            else:
                if resolve_model_name_or_path(self.reference_model_name) == resolve_model_name_or_path(self.scoring_model_name):
                    logits_ref = logits_score
                else:
                    reference_tokenized = self._tokenize(self.reference_tokenizer, text, self.reference_device)
                    if not torch.all(reference_tokenized.input_ids[:, 1:].cpu() == labels.cpu()):
                        raise ValueError("Reference and scoring tokenizers produced mismatched token IDs.")
                    logits_ref = self.reference_model(**reference_tokenized).logits[:, :-1].to(logits_score.device)
                score = self._lastde_doubleplus_score(logits_score, logits_ref, labels)

        score_key = f"{self.method}_score"
        result: dict[str, float | int] = {
            "ai_score": score,
            "lastde_score": score,
            score_key: score,
            "ntokens": ntokens,
        }
        return result
