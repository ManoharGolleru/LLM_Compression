from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmcompress.reporting.schema import EvidenceKind, RunReport


@dataclass(frozen=True)
class ReportBounds:
    """Limits applied before report serialization to keep generated reports reviewable."""

    max_sections: int = 12
    max_metrics_per_section: int = 40
    max_string_chars: int = 400
    max_json_bytes: int = 128_000
    max_markdown_bytes: int = 128_000

    def validate(self) -> None:
        for name, value in self.__dict__.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")


def _bounded_string(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "…"


def _bound_value(value: Any, string_limit: int) -> Any:
    if isinstance(value, str):
        return _bounded_string(value, string_limit)
    if isinstance(value, list):
        return [_bound_value(item, string_limit) for item in value]
    if isinstance(value, tuple):
        return [_bound_value(item, string_limit) for item in value]
    if isinstance(value, dict):
        return {str(k): _bound_value(v, string_limit) for k, v in value.items()}
    return value


def _bounded_report_dict(report: RunReport, bounds: ReportBounds) -> dict[str, Any]:
    bounds.validate()
    data = report.to_dict()
    data["title"] = _bounded_string(data["title"], bounds.max_string_chars)
    data["bundle"] = _bound_value(data["bundle"], bounds.max_string_chars)
    sections = []
    for section in data["sections"][: bounds.max_sections]:
        bounded = _bound_value(section, bounds.max_string_chars)
        bounded["metrics"] = bounded["metrics"][: bounds.max_metrics_per_section]
        sections.append(bounded)
    data["sections"] = sections
    if len(report.sections) > bounds.max_sections:
        data["truncated"] = {"sections_omitted": len(report.sections) - bounds.max_sections}
    return data


def _assert_size(payload: str, limit: int, kind: str) -> None:
    size = len(payload.encode("utf-8"))
    if size > limit:
        raise ValueError(f"{kind} report is {size} bytes, exceeding bound {limit}")


def json_report(report: RunReport, bounds: ReportBounds | None = None) -> str:
    bounds = bounds or ReportBounds()
    payload = json.dumps(_bounded_report_dict(report, bounds), indent=2, sort_keys=True) + "\n"
    _assert_size(payload, bounds.max_json_bytes, "JSON")
    return payload


def markdown_report(report: RunReport, bounds: ReportBounds | None = None) -> str:
    bounds = bounds or ReportBounds()
    data = _bounded_report_dict(report, bounds)
    lines = [f"# {data['title']}", "", f"Schema: `{data['schema_version']}`", "", "## Run bundle", ""]
    bundle = data["bundle"]
    lines.extend([
        f"- Schema: `{bundle['schema_version']}`",
        f"- Run ID: `{bundle['run_id']}`",
        f"- Command: `{' '.join(bundle['command'])}`",
        "",
    ])
    for section in data["sections"]:
        lines.extend([f"## {section['title']}", ""])
        if section["metrics"]:
            lines.extend(["| Metric | Value | Label | Unit | Notes |", "| --- | --- | --- | --- | --- |"])
            for metric in section["metrics"]:
                value = "—" if EvidenceKind(metric["evidence"]) is EvidenceKind.UNAVAILABLE else metric["value"]
                lines.append(
                    f"| {metric['name']} | {value} | {metric['evidence']} | {metric.get('unit', '')} | {metric.get('notes', '')} |"
                )
            lines.append("")
        for note in section["notes"]:
            lines.append(f"- {note}")
        if section["notes"]:
            lines.append("")
    if "truncated" in data:
        lines.append(f"_Report truncated: {data['truncated']['sections_omitted']} section(s) omitted._")
    payload = "\n".join(lines).rstrip() + "\n"
    _assert_size(payload, bounds.max_markdown_bytes, "Markdown")
    return payload


def write_json_report(report: RunReport, path: str | Path, bounds: ReportBounds | None = None) -> None:
    Path(path).write_text(json_report(report, bounds), encoding="utf-8")


def write_markdown_report(report: RunReport, path: str | Path, bounds: ReportBounds | None = None) -> None:
    Path(path).write_text(markdown_report(report, bounds), encoding="utf-8")
