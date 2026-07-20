from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class TensorDiagnostics:
    parameters: int
    mean: float
    variance: float
    skew: float
    kurtosis: float
    tail_mass_3sigma: float
    outlier_rate_6sigma: float
    sign_balance_positive: float
    effective_rank: float
    top1_singular_fraction: float
    value_kind: str = "measured"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def diagnose_tensor(tensor: np.ndarray) -> TensorDiagnostics:
    arr = np.asarray(tensor, dtype=np.float64)
    flat = arr.reshape(-1)
    if flat.size == 0:
        raise ValueError("cannot diagnose an empty tensor")
    mean = float(np.mean(flat))
    centered = flat - mean
    variance = float(np.mean(centered * centered))
    std = variance ** 0.5
    if std == 0:
        skew = 0.0
        kurtosis = 0.0
        tail = 0.0
        outliers = 0.0
    else:
        z = centered / std
        skew = float(np.mean(z ** 3))
        kurtosis = float(np.mean(z ** 4))
        tail = float(np.mean(np.abs(z) > 3.0))
        outliers = float(np.mean(np.abs(z) > 6.0))
    sign_balance = float(np.mean(flat >= 0))
    mat = arr.reshape(arr.shape[0], -1) if arr.ndim >= 2 else arr.reshape(1, -1)
    singular = np.linalg.svd(mat, compute_uv=False)
    total = float(np.sum(singular))
    if total == 0.0:
        effective_rank = 0.0
        top1 = 0.0
    else:
        probs = singular / total
        entropy = -float(np.sum(probs * np.log(probs + 1e-12)))
        effective_rank = float(np.exp(entropy))
        top1 = float(singular[0] / total)
    return TensorDiagnostics(
        parameters=int(flat.size),
        mean=mean,
        variance=variance,
        skew=skew,
        kurtosis=kurtosis,
        tail_mass_3sigma=tail,
        outlier_rate_6sigma=outliers,
        sign_balance_positive=sign_balance,
        effective_rank=effective_rank,
        top1_singular_fraction=top1,
    )
