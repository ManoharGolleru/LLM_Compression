from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from llmcompress.accounting import ByteAccount
from .base import RepresentationResult


@dataclass(frozen=True)
class SymmetricUniformQuantizer:
    """Deterministic symmetric per-tensor scalar quantization baseline."""

    bits: int
    name: str = "symmetric_uniform"

    def fit(self, tensor: np.ndarray) -> RepresentationResult:
        if self.bits < 1 or self.bits > 16:
            raise ValueError("bits must be in [1, 16]")
        arr = np.asarray(tensor, dtype=np.float32)
        levels = (2 ** (self.bits - 1)) - 1
        if levels <= 0:
            scale = float(np.mean(np.abs(arr))) if arr.size else 1.0
            q = np.where(arr >= 0, 1.0, -1.0).astype(np.float32)
            rec = q * scale
        else:
            max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
            scale = max_abs / levels if max_abs else 1.0
            q = np.clip(np.rint(arr / scale), -levels, levels).astype(np.int32)
            rec = (q.astype(np.float32) * scale).astype(np.float32)
        payload_bits = arr.size * self.bits
        payload_bytes = (payload_bits + 7) // 8
        # dtype tag + scale float32 + ndim + shape uint64s + bitwidth
        metadata_bytes = 1 + 4 + 1 + 8 * arr.ndim + 1
        return RepresentationResult(
            name=f"{self.name}_{self.bits}bit",
            reconstructed=rec,
            account=ByteAccount(payload_bytes=payload_bytes, metadata_bytes=metadata_bytes),
            metadata={"bits": self.bits, "scale": scale, "shape": list(arr.shape)},
        )
