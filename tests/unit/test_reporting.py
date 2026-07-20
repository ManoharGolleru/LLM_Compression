import json

import pytest

from llmcompress.reporting import (
    EvidenceKind,
    ReportBounds,
    ReportMetric,
    ReportSection,
    RunBundle,
    RunReport,
    write_json_report,
    write_markdown_report,
)
from llmcompress.reporting.writers import json_report, markdown_report


def _report() -> RunReport:
    return RunReport(
        title="Synthetic compression report",
        bundle=RunBundle(run_id="run-1", command=("llmcompress", "synthetic-screen"), inputs={"seed": 0}),
        sections=(
            ReportSection(
                "Accounting",
                metrics=(
                    ReportMetric("encoded bytes", 128, EvidenceKind.MEASURED, "bytes"),
                    ReportMetric("effective bpw", 2.0, EvidenceKind.DERIVED, "bits/weight"),
                    ReportMetric("estimated speedup", 1.5, EvidenceKind.PROJECTED, "x"),
                    ReportMetric("perplexity delta", evidence=EvidenceKind.UNAVAILABLE),
                ),
            ),
        ),
    )


def test_json_writer_labels_value_provenance(tmp_path):
    path = tmp_path / "report.json"
    write_json_report(_report(), path)

    payload = json.loads(path.read_text())
    labels = [metric["evidence"] for metric in payload["sections"][0]["metrics"]]
    assert labels == ["measured", "derived", "projected", "unavailable"]
    assert payload["bundle"]["schema_version"] == "run-bundle/v1"


def test_markdown_writer_labels_unavailable_values(tmp_path):
    path = tmp_path / "report.md"
    write_markdown_report(_report(), path)

    markdown = path.read_text()
    assert "| encoded bytes | 128 | measured | bytes |" in markdown
    assert "| perplexity delta | — | unavailable |" in markdown
    assert "## Run bundle" in markdown


def test_report_generation_is_bounded():
    report = RunReport(
        title="x" * 20,
        bundle=RunBundle(run_id="run-1", command=("cmd",)),
        sections=tuple(ReportSection(f"s{i}", (ReportMetric("m", "y" * 20, EvidenceKind.MEASURED),)) for i in range(3)),
    )

    payload = json.loads(json_report(report, ReportBounds(max_sections=2, max_string_chars=5)))
    assert len(payload["sections"]) == 2
    assert payload["title"] == "xxxx…"
    assert payload["sections"][0]["metrics"][0]["value"] == "yyyy…"
    assert payload["truncated"] == {"sections_omitted": 1}


def test_unavailable_metric_rejects_values():
    with pytest.raises(ValueError):
        ReportMetric("bad", 1, EvidenceKind.UNAVAILABLE)


def test_markdown_size_bound_is_enforced():
    with pytest.raises(ValueError):
        markdown_report(_report(), ReportBounds(max_markdown_bytes=10))
