from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ResourceLimits:
    """Conservative limits for local research jobs."""

    max_models: int = 8
    max_model_bytes: int = 40 * 1024**3
    max_total_model_bytes: int = 120 * 1024**3
    min_free_disk_bytes: int = 5 * 1024**3

    def __post_init__(self) -> None:
        values = asdict(self)
        for name, value in values.items():
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.max_models < 1:
            raise ValueError("max_models must be at least 1")

    def to_json_dict(self) -> dict[str, int]:
        return dict(asdict(self))


@dataclass(frozen=True)
class PreflightFinding:
    code: str
    message: str
    severity: str = "error"
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.severity not in {"error", "warning"}:
            raise ValueError("severity must be 'error' or 'warning'")

    def to_json_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass(frozen=True)
class PreflightReport:
    ok: bool
    findings: tuple[PreflightFinding, ...]
    environment: dict[str, Any]
    limits: ResourceLimits

    def to_json_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "ok": self.ok,
                "findings": [finding.to_json_dict() for finding in self.findings],
                "environment": self.environment,
                "limits": self.limits.to_json_dict(),
            }
        )

    def to_json(self) -> str:
        return json.dumps(self.to_json_dict(), sort_keys=True)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def collect_environment(path: str | os.PathLike[str] = ".") -> dict[str, Any]:
    usage = os.statvfs(path)
    free_disk = usage.f_bavail * usage.f_frsize
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cwd": str(Path.cwd()),
        "checked_path": str(Path(path)),
        "free_disk_bytes": free_disk,
    }


def run_preflight(
    *,
    model_count: int,
    model_bytes: int,
    total_model_bytes: int | None = None,
    limits: ResourceLimits | None = None,
    path: str | os.PathLike[str] = ".",
) -> PreflightReport:
    """Validate a planned model-panel run against bounded resource limits."""

    active_limits = limits or ResourceLimits()
    total = model_bytes * model_count if total_model_bytes is None else total_model_bytes
    findings: list[PreflightFinding] = []

    if model_count < 1:
        findings.append(PreflightFinding("model_count_empty", "model_count must be at least 1"))
    if model_count > active_limits.max_models:
        findings.append(
            PreflightFinding(
                "too_many_models",
                "model_count exceeds the configured maximum",
                details={"model_count": model_count, "max_models": active_limits.max_models},
            )
        )
    if model_bytes < 0 or total < 0:
        findings.append(PreflightFinding("negative_size", "model sizes must be non-negative"))
    if model_bytes > active_limits.max_model_bytes:
        findings.append(
            PreflightFinding(
                "model_too_large",
                "single model size exceeds the configured maximum",
                details={"model_bytes": model_bytes, "max_model_bytes": active_limits.max_model_bytes},
            )
        )
    if total > active_limits.max_total_model_bytes:
        findings.append(
            PreflightFinding(
                "panel_too_large",
                "total model-panel size exceeds the configured maximum",
                details={"total_model_bytes": total, "max_total_model_bytes": active_limits.max_total_model_bytes},
            )
        )

    environment = collect_environment(path)
    free_disk = int(environment["free_disk_bytes"])
    if free_disk < active_limits.min_free_disk_bytes:
        findings.append(
            PreflightFinding(
                "low_disk",
                "available disk is below the configured safety floor",
                details={"free_disk_bytes": free_disk, "min_free_disk_bytes": active_limits.min_free_disk_bytes},
            )
        )

    return PreflightReport(
        ok=not any(finding.severity == "error" for finding in findings),
        findings=tuple(findings),
        environment=environment,
        limits=active_limits,
    )
