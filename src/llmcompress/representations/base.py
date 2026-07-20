from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from llmcompress.accounting import ByteAccount


@dataclass(frozen=True)
class RepresentationResult:
    name: str
    reconstructed: np.ndarray
    account: ByteAccount
    metadata: dict[str, object]


class Representation(Protocol):
    name: str

    def fit(self, tensor: np.ndarray) -> RepresentationResult:
        """Fit a hard representation and return the exact evaluated reconstruction."""
