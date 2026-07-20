from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from llmcompress.api.experimental import _synthetic_tensor
from llmcompress.diagnostics import diagnose_tensor
from llmcompress.reporting import EvidenceKind, ReportMetric, ReportSection, RunBundle, RunReport, write_json_report, write_markdown_report
from llmcompress.search import screen_tensor


def run_synthetic_frontier(
    *,
    output_dir: str | Path,
    kinds: tuple[str, ...] = ("gaussian", "heavy_tail", "outlier"),
    seeds: tuple[int, ...] = (0, 1, 2),
    rows: int = 64,
    cols: int = 64,
) -> dict[str, object]:
    """Run a deterministic multi-distribution synthetic frontier screen."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict[str, object]] = []
    for kind in kinds:
        for seed in seeds:
            tensor = _synthetic_tensor(kind, rows, cols, seed)
            diagnostics = diagnose_tensor(tensor).to_dict()
            scores = [asdict(score) for score in screen_tensor(tensor)]
            best_by_error = min(scores, key=lambda item: item["mse"])
            best_under_3bpw = min((s for s in scores if s["bpw"] <= 3.0), key=lambda item: item["mse"], default=None)
            rows_out.append({
                "kind": kind,
                "seed": seed,
                "shape": [rows, cols],
                "diagnostics": diagnostics,
                "scores": scores,
                "best_by_error": best_by_error,
                "best_under_3bpw": best_under_3bpw,
            })
    payload = {
        "protocol": "synthetic-frontier/v1",
        "rows": rows,
        "cols": cols,
        "kinds": list(kinds),
        "seeds": list(seeds),
        "results": rows_out,
        "value_kind": "measured",
        "scope": "synthetic matrices only; no complete-model quality claim",
    }
    (out / "frontier.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sections = []
    for item in rows_out:
        best = item["best_by_error"]
        under = item["best_under_3bpw"]
        sections.append(
            ReportSection(
                f"{item['kind']} seed {item['seed']}",
                metrics=(
                    ReportMetric("best error representation", best["name"], EvidenceKind.MEASURED),
                    ReportMetric("best error bpw", best["bpw"], EvidenceKind.DERIVED, "bits/weight"),
                    ReportMetric("best error mse", best["mse"], EvidenceKind.MEASURED),
                    ReportMetric("best <=3bpw representation", None if under is None else under["name"], EvidenceKind.UNAVAILABLE if under is None else EvidenceKind.MEASURED),
                    ReportMetric("tail mass 3sigma", item["diagnostics"]["tail_mass_3sigma"], EvidenceKind.MEASURED),
                ),
                notes=("Synthetic-only screening result; not evidence of model behavior.",),
            )
        )
    report = RunReport(
        title="Synthetic representation frontier",
        bundle=RunBundle(run_id=out.name, command=("llmcompress", "synthetic-frontier"), inputs={"kinds": list(kinds), "seeds": list(seeds), "rows": rows, "cols": cols}),
        sections=tuple(sections),
    )
    write_json_report(report, out / "frontier.report.json")
    write_markdown_report(report, out / "frontier.report.md")
    return payload
