from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ByteAccount:
    """Complete-size accounting for a representation.

    `payload_bytes` stores the hard values needed by the decoder; `metadata_bytes`
    stores scales, shapes, tensor names, codebooks, manifests, and alignment; and
    `container_overhead_bytes` stores file framing such as GGUF or research-container
    headers. This intentionally separates disk archive bytes from resident bytes.
    """

    payload_bytes: int
    metadata_bytes: int = 0
    container_overhead_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.metadata_bytes + self.container_overhead_bytes


@dataclass(frozen=True)
class EffectiveBits:
    original_parameters: int
    complete_bytes: int

    @property
    def bpw(self) -> float:
        if self.original_parameters <= 0:
            raise ValueError("original_parameters must be positive")
        return (8.0 * self.complete_bytes) / self.original_parameters
