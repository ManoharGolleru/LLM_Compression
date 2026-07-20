from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol


@dataclass(frozen=True)
class RuntimeMeasurement:
    backend: str
    supported: bool
    loaded_weight_memory_bytes: int | None = None
    peak_process_memory_bytes: int | None = None
    prompt_tokens_per_second: float | None = None
    generation_tokens_per_second: float | None = None
    value_kind: str = "unavailable"
    notes: str = "runtime backend not measured"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class RuntimeBackend(Protocol):
    name: str

    def measure(self, artifact_path: str) -> RuntimeMeasurement:
        """Load an artifact and measure runtime behavior when supported."""
