from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from llmcompress.accounting import ByteAccount
from .base import RepresentationResult


@dataclass(frozen=True)
class AdditiveBinaryBases:
    """Greedy additive binary-basis baseline for near-1-bit research gates.

    Reconstructs W as sum_j alpha_j * sign(residual_j). This is a simple hard
    baseline, not a deployable kernel format.
    """

    bases: int = 1
    name: str = "additive_binary_bases"

    def fit(self, tensor: np.ndarray) -> RepresentationResult:
        if self.bases < 1:
            raise ValueError("bases must be positive")
        arr = np.asarray(tensor, dtype=np.float32)
        residual = arr.copy()
        rec = np.zeros_like(arr, dtype=np.float32)
        alphas: list[float] = []
        for _ in range(self.bases):
            signs = np.where(residual >= 0, 1.0, -1.0).astype(np.float32)
            alpha = float(np.mean(np.abs(residual))) if residual.size else 0.0
            rec += alpha * signs
            residual = arr - rec
            alphas.append(alpha)
        payload_bits = arr.size * self.bases
        payload_bytes = (payload_bits + 7) // 8
        metadata_bytes = 1 + 4 * self.bases + 1 + 8 * arr.ndim
        return RepresentationResult(
            name=f"{self.name}_{self.bases}basis",
            reconstructed=rec,
            account=ByteAccount(payload_bytes=payload_bytes, metadata_bytes=metadata_bytes),
            metadata={"bases": self.bases, "alphas": alphas, "shape": list(arr.shape)},
        )
