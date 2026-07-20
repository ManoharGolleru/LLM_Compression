from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from llmcompress.accounting import ByteAccount
from .base import RepresentationResult


@dataclass(frozen=True)
class GroupwiseSymmetricUniformQuantizer:
    """Block/group-wise symmetric scalar quantization baseline.

    The last dimension is split into fixed groups, each with an independent scale.
    This tests whether channel/local scale heterogeneity justifies extra metadata.
    """

    bits: int
    group_size: int = 32
    name: str = "groupwise_symmetric_uniform"

    def fit(self, tensor: np.ndarray) -> RepresentationResult:
        if self.bits < 2 or self.bits > 16:
            raise ValueError("bits must be in [2, 16]")
        if self.group_size < 1:
            raise ValueError("group_size must be positive")
        arr = np.asarray(tensor, dtype=np.float32)
        flat = arr.reshape(-1, arr.shape[-1]) if arr.ndim else arr.reshape(1, 1)
        rec = np.empty_like(flat, dtype=np.float32)
        scales: list[float] = []
        levels = (2 ** (self.bits - 1)) - 1
        for row_index in range(flat.shape[0]):
            row = flat[row_index]
            for start in range(0, row.shape[0], self.group_size):
                end = min(start + self.group_size, row.shape[0])
                block = row[start:end]
                max_abs = float(np.max(np.abs(block))) if block.size else 0.0
                scale = max_abs / levels if max_abs else 1.0
                q = np.clip(np.rint(block / scale), -levels, levels).astype(np.int32)
                rec[row_index, start:end] = (q.astype(np.float32) * scale).astype(np.float32)
                scales.append(scale)
        payload_bits = arr.size * self.bits
        payload_bytes = (payload_bits + 7) // 8
        metadata_bytes = 1 + 1 + 2 + 4 * len(scales) + 1 + 8 * arr.ndim
        return RepresentationResult(
            name=f"{self.name}_{self.bits}bit_g{self.group_size}",
            reconstructed=rec.reshape(arr.shape),
            account=ByteAccount(payload_bytes=payload_bytes, metadata_bytes=metadata_bytes),
            metadata={"bits": self.bits, "group_size": self.group_size, "scale_count": len(scales), "shape": list(arr.shape)},
        )
