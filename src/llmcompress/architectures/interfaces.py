from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Protocol


class TensorRole(StrEnum):
    EMBEDDING = "embedding"
    LM_HEAD = "lm_head"
    ATTENTION = "attention"
    FFN = "ffn"
    NORM = "norm"
    ROUTER = "router"
    EXPERT = "expert"
    RECURRENT_STATE = "recurrent_state"
    OTHER = "other"


@dataclass(frozen=True)
class ArchitectureReport:
    architecture: str
    supported: bool
    parameter_count: int | None = None
    tied_embeddings: bool | None = None
    tensor_roles: dict[str, TensorRole] | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["tensor_roles"] = {k: str(v) for k, v in (self.tensor_roles or {}).items()}
        return data


class ModelAdapter(Protocol):
    architecture: str

    def inspect(self) -> ArchitectureReport:
        """Return architecture/tensor-role information without unsafe remote code."""


def classify_tensor_role(name: str) -> TensorRole:
    lowered = name.lower()
    if "embed" in lowered or "wte" in lowered:
        return TensorRole.EMBEDDING
    if "lm_head" in lowered or "output" in lowered and "norm" not in lowered:
        return TensorRole.LM_HEAD
    if any(part in lowered for part in ("q_proj", "k_proj", "v_proj", "o_proj", "attention", "attn")):
        return TensorRole.ATTENTION
    if any(part in lowered for part in ("mlp", "ffn", "gate_proj", "up_proj", "down_proj")):
        return TensorRole.FFN
    if "norm" in lowered or "ln_" in lowered:
        return TensorRole.NORM
    if "router" in lowered:
        return TensorRole.ROUTER
    if "expert" in lowered:
        return TensorRole.EXPERT
    if any(part in lowered for part in ("conv", "state", "recurrent")):
        return TensorRole.RECURRENT_STATE
    return TensorRole.OTHER
