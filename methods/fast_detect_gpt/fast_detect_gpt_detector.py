"""Fast-DetectGPT detector (self-contained in the benchmark)."""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from scipy.stats import norm
from transformers import AutoModelForCausalLM, AutoTokenizer


SOURCE_DIR = Path(__file__).resolve().parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

DEFAULT_SAMPLING_MODEL = (
    "/ssd/guorui/.cache/huggingface/hub/models--tiiuae--falcon-7b/"
    "snapshots/ec89142b67d748a1865ea4451372db8313ada0d8"
)
DEFAULT_SCORING_MODEL = (
    "/ssd/guorui/.cache/huggingface/hub/models--tiiuae--falcon-7b-instruct/"
    "snapshots/8782b5c5d8c9290412416618f36a133653e85285"
)
DEFAULT_CACHE_DIR = "/ssd/guorui/.cache/huggingface"
DEVICE_1 = "cuda:0" if torch.cuda.is_available() else "cpu"
DEVICE_2 = "cuda:1" if torch.cuda.device_count() > 1 else DEVICE_1

huggingface_config = {
    "TOKEN": os.environ.get("HF_TOKEN", None),
}

PROBABILITY_DISTRIBUTIONS: dict[str, dict[str, float]] = {
    "gpt-j-6B_gpt-neo-2.7B": {"mu0": 0.2713, "sigma0": 0.9366, "mu1": 2.2334, "sigma1": 1.8731},
    "gpt-neo-2.7B_gpt-neo-2.7B": {"mu0": -0.2489, "sigma0": 0.9968, "mu1": 1.8983, "sigma1": 1.9935},
    "falcon-7b_falcon-7b-instruct": {"mu0": -0.0707, "sigma0": 0.9520, "mu1": 2.9306, "sigma1": 1.9039},
}


MODEL_ALIASES = {
    "falcon-7b": DEFAULT_SAMPLING_MODEL,
    "tiiuae/falcon-7b": DEFAULT_SAMPLING_MODEL,
    "falcon-7b-instruct": DEFAULT_SCORING_MODEL,
    "tiiuae/falcon-7b-instruct": DEFAULT_SCORING_MODEL,
}

MODEL_DISTRIBUTION_ALIASES = {
    DEFAULT_SAMPLING_MODEL: "falcon-7b",
    DEFAULT_SCORING_MODEL: "falcon-7b-instruct",
    "falcon-7b": "falcon-7b",
    "tiiuae/falcon-7b": "falcon-7b",
    "falcon-7b-instruct": "falcon-7b-instruct",
    "tiiuae/falcon-7b-instruct": "falcon-7b-instruct",
}


def resolve_model_name_or_path(model_name_or_path: str) -> str:
    return MODEL_ALIASES.get(model_name_or_path, model_name_or_path)


def distribution_alias(model_name_or_path: str) -> str:
    return MODEL_DISTRIBUTION_ALIASES.get(model_name_or_path, MODEL_DISTRIBUTION_ALIASES.get(resolve_model_name_or_path(model_name_or_path), model_name_or_path))


def load_falcon_tokenizer(model_name_or_path: str) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_name_or_path(model_name_or_path),
        token=huggingface_config["TOKEN"],
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_falcon_model(model_name_or_path: str, *, device: str, use_bfloat16: bool) -> Any:
    return AutoModelForCausalLM.from_pretrained(
        resolve_model_name_or_path(model_name_or_path),
        device_map={"": device},
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if use_bfloat16 else torch.float32,
        token=huggingface_config["TOKEN"],
    )


def compute_prob_norm(score: float, *, mu0: float, sigma0: float, mu1: float, sigma1: float) -> float:
    pdf_value0 = norm.pdf(score, loc=mu0, scale=sigma0)
    pdf_value1 = norm.pdf(score, loc=mu1, scale=sigma1)
    denom = pdf_value0 + pdf_value1
    return float(pdf_value1 / denom) if denom > 0 else float("nan")


def get_samples(logits: torch.Tensor) -> torch.Tensor:
    assert logits.shape[0] == 1
    nsamples = 10000
    lprobs = F.log_softmax(logits, dim=-1)
    distrib = torch.distributions.categorical.Categorical(logits=lprobs)
    return distrib.sample([nsamples]).permute([1, 2, 0])


def get_likelihood(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    assert logits.shape[0] == 1
    assert labels.shape[0] == 1
    labels = labels.unsqueeze(-1) if labels.ndim == logits.ndim - 1 else labels
    lprobs = F.log_softmax(logits, dim=-1)
    return lprobs.gather(dim=-1, index=labels).mean(dim=1)


def get_sampling_discrepancy(logits_ref: torch.Tensor, logits_score: torch.Tensor, labels: torch.Tensor) -> float:
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1
    if logits_ref.size(-1) != logits_score.size(-1):
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]

    samples = get_samples(logits_ref)
    log_likelihood_x = get_likelihood(logits_score, labels)
    log_likelihood_x_tilde = get_likelihood(logits_score, samples)
    miu_tilde = log_likelihood_x_tilde.mean(dim=-1)
    sigma_tilde = log_likelihood_x_tilde.std(dim=-1)
    discrepancy = (log_likelihood_x.squeeze(-1) - miu_tilde) / sigma_tilde
    return float(discrepancy.item())


def get_sampling_discrepancy_analytic(logits_ref: torch.Tensor, logits_score: torch.Tensor, labels: torch.Tensor) -> float:
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1
    if logits_ref.size(-1) != logits_score.size(-1):
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]

    labels = labels.unsqueeze(-1) if labels.ndim == logits_score.ndim - 1 else labels
    lprobs_score = F.log_softmax(logits_score, dim=-1)
    probs_ref = F.softmax(logits_ref, dim=-1)
    log_likelihood = lprobs_score.gather(dim=-1, index=labels).squeeze(-1)
    mean_ref = (probs_ref * lprobs_score).sum(dim=-1)
    var_ref = (probs_ref * torch.square(lprobs_score)).sum(dim=-1) - torch.square(mean_ref)
    discrepancy = (log_likelihood.sum(dim=-1) - mean_ref.sum(dim=-1)) / var_ref.sum(dim=-1).sqrt()
    return float(discrepancy.mean().item())


class FastDetectGPTDetector:
    def __init__(
        self,
        *,
        sampling_model_name: str = DEFAULT_SAMPLING_MODEL,
        scoring_model_name: str = DEFAULT_SCORING_MODEL,
        device: str = "cuda",
        cache_dir: str = DEFAULT_CACHE_DIR,
        analytic: bool = True,
        max_length: int = 0,
        use_bfloat16: bool = True,
    ) -> None:
        self.sampling_model_name = sampling_model_name
        self.scoring_model_name = scoring_model_name
        self.sampling_device = DEVICE_1 if device == "cuda" else device
        self.scoring_device = DEVICE_2 if device == "cuda" else device
        self.cache_dir = cache_dir
        self.analytic = analytic
        self.max_length = max_length
        self.use_bfloat16 = use_bfloat16
        self.criterion_fn = get_sampling_discrepancy_analytic if analytic else get_sampling_discrepancy

        self.scoring_tokenizer = load_falcon_tokenizer(scoring_model_name)
        self.scoring_model = load_falcon_model(
            scoring_model_name,
            device=self.scoring_device,
            use_bfloat16=use_bfloat16,
        )
        self.scoring_model.eval()

        if resolve_model_name_or_path(sampling_model_name) == resolve_model_name_or_path(scoring_model_name):
            self.sampling_tokenizer = self.scoring_tokenizer
            self.sampling_model = self.scoring_model
            self.sampling_device = self.scoring_device
        else:
            self.sampling_tokenizer = load_falcon_tokenizer(sampling_model_name)
            self.sampling_model = load_falcon_model(
                sampling_model_name,
                device=self.sampling_device,
                use_bfloat16=use_bfloat16,
            )
            self.sampling_model.eval()

        self.distribution = PROBABILITY_DISTRIBUTIONS.get(
            f"{distribution_alias(sampling_model_name)}_{distribution_alias(scoring_model_name)}"
        )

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

    def compute_score(self, text: str) -> dict[str, float | int]:
        tokenized = self._tokenize(self.scoring_tokenizer, text, self.scoring_device)
        labels = tokenized.input_ids[:, 1:]
        ntokens = int(labels.size(1))
        if ntokens <= 0:
            return {"ai_score": float("nan"), "fast_detect_gpt_criterion": float("nan"), "prob_ai": float("nan"), "ntokens": 0}

        with torch.no_grad():
            logits_score = self.scoring_model(**tokenized).logits[:, :-1]
            if resolve_model_name_or_path(self.sampling_model_name) == resolve_model_name_or_path(self.scoring_model_name):
                logits_ref = logits_score
            else:
                sampling_tokenized = self._tokenize(self.sampling_tokenizer, text, self.sampling_device)
                if not torch.all(sampling_tokenized.input_ids[:, 1:].cpu() == labels.cpu()):
                    raise ValueError("Sampling and scoring tokenizers produced mismatched token IDs.")
                logits_ref = self.sampling_model(**sampling_tokenized).logits[:, :-1].to(logits_score.device)
            criterion = float(self.criterion_fn(logits_ref, logits_score, labels))

        prob_ai = float("nan")
        if self.distribution is not None and torch.isfinite(torch.tensor(criterion)):
            prob_ai = compute_prob_norm(criterion, **self.distribution)
        return {
            "ai_score": criterion,
            "fast_detect_gpt_criterion": criterion,
            "prob_ai": prob_ai,
            "ntokens": ntokens,
        }
