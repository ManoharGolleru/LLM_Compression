from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Mapping


class EvidenceKind(StrEnum):
    """Provenance labels used by report writers."""

    MEASURED = "measured"
    DERIVED = "derived"
    PROJECTED = "projected"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class ReportMetric:
    """A single report value with explicit evidence provenance."""

    name: str
    value: Any = None
    evidence: EvidenceKind | str = EvidenceKind.UNAVAILABLE
    unit: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("metric name must be non-empty")
        object.__setattr__(self, "evidence", EvidenceKind(self.evidence))
        if EvidenceKind(self.evidence) is EvidenceKind.UNAVAILABLE and self.value is not None:
            raise ValueError("unavailable metrics must not carry a value")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name, "value": self.value, "evidence": str(self.evidence)}
        if self.unit is not None:
            data["unit"] = self.unit
        if self.notes:
            data["notes"] = self.notes
        return data


@dataclass(frozen=True)
class ReportSection:
    title: str
    metrics: tuple[ReportMetric, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.title:
            raise ValueError("section title must be non-empty")
        object.__setattr__(self, "metrics", tuple(self.metrics))
        object.__setattr__(self, "notes", tuple(self.notes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "metrics": [metric.to_dict() for metric in self.metrics],
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class RunBundle:
    """Stable schema for the inputs and outputs associated with one run."""

    run_id: str
    command: tuple[str, ...]
    inputs: Mapping[str, Any] = field(default_factory=dict)
    artifacts: Mapping[str, str] = field(default_factory=dict)
    schema_version: str = "run-bundle/v1"

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        if not self.command:
            raise ValueError("command must be non-empty")
        object.__setattr__(self, "command", tuple(self.command))
        object.__setattr__(self, "inputs", dict(self.inputs))
        object.__setattr__(self, "artifacts", dict(self.artifacts))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "command": list(self.command),
            "inputs": dict(self.inputs),
            "artifacts": dict(self.artifacts),
        }


@dataclass(frozen=True)
class RunReport:
    title: str
    bundle: RunBundle
    sections: tuple[ReportSection, ...]
    schema_version: str = "llmcompress-report/v1"

    def __post_init__(self) -> None:
        if not self.title:
            raise ValueError("report title must be non-empty")
        object.__setattr__(self, "sections", tuple(self.sections))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "title": self.title,
            "bundle": self.bundle.to_dict(),
            "sections": [section.to_dict() for section in self.sections],
        }
