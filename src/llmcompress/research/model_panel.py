from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from llmcompress.research.preflight import ResourceLimits, run_preflight


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    model_id: str
    revision: str
    license: str
    parameter_count: int | None = None
    estimated_size_bytes: int = 0
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for field_name in ("name", "provider", "model_id", "revision", "license"):
            if not getattr(self, field_name):
                raise ValueError(f"{field_name} is required")
        if self.parameter_count is not None and self.parameter_count < 0:
            raise ValueError("parameter_count must be non-negative")
        if self.estimated_size_bytes < 0:
            raise ValueError("estimated_size_bytes must be non-negative")
        object.__setattr__(self, "tags", tuple(str(tag) for tag in self.tags))

    def to_json_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tags"] = list(self.tags)
        return data


@dataclass(frozen=True)
class ModelPanel:
    models: tuple[ModelSpec, ...]
    limits: ResourceLimits = field(default_factory=ResourceLimits)

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", tuple(self.models))
        if len(self.models) > self.limits.max_models:
            raise ValueError("model panel exceeds max_models")
        names = [model.name for model in self.models]
        if len(set(names)) != len(names):
            raise ValueError("model names must be unique")
        report = run_preflight(
            model_count=max(len(self.models), 1),
            model_bytes=max((m.estimated_size_bytes for m in self.models), default=0),
            total_model_bytes=sum(m.estimated_size_bytes for m in self.models),
            limits=self.limits,
        )
        if not report.ok:
            codes = ", ".join(finding.code for finding in report.findings)
            raise ValueError(f"model panel failed preflight: {codes}")

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "limits": self.limits.to_json_dict(),
            "models": [model.to_json_dict() for model in self.models],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_json_dict(), sort_keys=True)

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> "ModelPanel":
        limits_data = data.get("limits", {})
        limits = ResourceLimits(**dict(limits_data)) if limits_data else ResourceLimits()
        models = tuple(_model_from_mapping(item) for item in data.get("models", ()))
        return cls(models=models, limits=limits)

    @classmethod
    def from_path(cls, path: str | Path) -> "ModelPanel":
        return cls.from_json_dict(json.loads(Path(path).read_text()))

    def write(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n")


def _model_from_mapping(data: Mapping[str, Any]) -> ModelSpec:
    item = dict(data)
    item["tags"] = tuple(item.get("tags", ()))
    return ModelSpec(**item)


class ModelPanelRegistry:
    def __init__(self, *, max_models: int = 8) -> None:
        self._max_models = max_models
        self._models: dict[str, ModelSpec] = {}

    def register(self, spec: ModelSpec) -> None:
        if spec.name not in self._models and len(self._models) >= self._max_models:
            raise ValueError("model registry is full")
        self._models[spec.name] = spec

    def extend(self, specs: Iterable[ModelSpec]) -> None:
        for spec in specs:
            self.register(spec)

    def panel(self, limits: ResourceLimits | None = None) -> ModelPanel:
        active_limits = limits or ResourceLimits(max_models=self._max_models)
        return ModelPanel(models=tuple(self._models.values()), limits=active_limits)

    def to_json_dict(self) -> dict[str, Any]:
        return self.panel().to_json_dict()
