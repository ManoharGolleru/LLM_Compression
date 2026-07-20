from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class DistributionMetrics:
    mean_kl: float
    mean_jsd: float
    top1_agreement: float
    topk_agreement: float
    centered_logit_cosine: float
    value_kind: str = "measured"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _kl(p: np.ndarray, q: np.ndarray, eps: float) -> np.ndarray:
    return np.sum(p * (np.log(p + eps) - np.log(q + eps)), axis=-1)


def compare_logits(reference_logits: np.ndarray, candidate_logits: np.ndarray, topk: int = 5, eps: float = 1e-12) -> DistributionMetrics:
    ref = np.asarray(reference_logits, dtype=np.float64)
    cand = np.asarray(candidate_logits, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"logit shape mismatch: {ref.shape} != {cand.shape}")
    if ref.ndim < 2:
        raise ValueError("logits must have a vocabulary axis")
    if topk < 1 or topk > ref.shape[-1]:
        raise ValueError("topk must be in [1, vocab_size]")
    p = _softmax(ref)
    q = _softmax(cand)
    mix = 0.5 * (p + q)
    ref_top = np.argmax(ref, axis=-1)
    cand_top = np.argmax(cand, axis=-1)
    ref_topk = np.argpartition(ref, -topk, axis=-1)[..., -topk:]
    cand_topk = np.argpartition(cand, -topk, axis=-1)[..., -topk:]
    topk_hits = [bool(set(a.tolist()) & set(b.tolist())) for a, b in zip(ref_topk.reshape(-1, topk), cand_topk.reshape(-1, topk))]
    ref_centered = ref - np.mean(ref, axis=-1, keepdims=True)
    cand_centered = cand - np.mean(cand, axis=-1, keepdims=True)
    denom = np.linalg.norm(ref_centered, axis=-1) * np.linalg.norm(cand_centered, axis=-1)
    cosine = np.divide(np.sum(ref_centered * cand_centered, axis=-1), denom, out=np.zeros_like(denom), where=denom > 0)
    return DistributionMetrics(
        mean_kl=float(np.mean(_kl(p, q, eps))),
        mean_jsd=float(np.mean(0.5 * _kl(p, mix, eps) + 0.5 * _kl(q, mix, eps))),
        top1_agreement=float(np.mean(ref_top == cand_top)),
        topk_agreement=float(np.mean(topk_hits)),
        centered_logit_cosine=float(np.mean(cosine)),
    )
