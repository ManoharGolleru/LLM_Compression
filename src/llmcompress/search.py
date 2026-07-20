from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from llmcompress.accounting import EffectiveBits
from llmcompress.representations import AdditiveBinaryBases, GroupwiseSymmetricUniformQuantizer, SymmetricUniformQuantizer


@dataclass(frozen=True)
class CandidateScore:
    name: str
    bpw: float
    mse: float
    max_abs_error: float
    metadata: dict[str, object]


def screen_tensor(tensor: np.ndarray) -> list[CandidateScore]:
    reps = [
        AdditiveBinaryBases(1),
        AdditiveBinaryBases(2),
        SymmetricUniformQuantizer(2),
        SymmetricUniformQuantizer(3),
        SymmetricUniformQuantizer(4),
        GroupwiseSymmetricUniformQuantizer(4, group_size=32),
        SymmetricUniformQuantizer(8),
        GroupwiseSymmetricUniformQuantizer(8, group_size=32),
    ]
    out: list[CandidateScore] = []
    arr = np.asarray(tensor, dtype=np.float32)
    for rep in reps:
        fit = rep.fit(arr)
        err = arr - fit.reconstructed
        out.append(CandidateScore(
            name=fit.name,
            bpw=EffectiveBits(arr.size, fit.account.total_bytes).bpw,
            mse=float(np.mean(err * err)),
            max_abs_error=float(np.max(np.abs(err))) if err.size else 0.0,
            metadata=fit.metadata,
        ))
    return sorted(out, key=lambda x: (x.bpw, x.mse))
