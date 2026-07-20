import json

import pytest

from llmcompress.research.preflight import PreflightFinding, ResourceLimits, run_preflight


def test_preflight_passes_and_serializes_json():
    report = run_preflight(
        model_count=2,
        model_bytes=10,
        limits=ResourceLimits(
            max_models=2,
            max_model_bytes=20,
            max_total_model_bytes=30,
            min_free_disk_bytes=0,
        ),
    )

    assert report.ok is True
    payload = json.loads(report.to_json())
    assert payload["ok"] is True
    assert payload["limits"]["max_models"] == 2
    assert "free_disk_bytes" in payload["environment"]


def test_preflight_reports_resource_safety_failures():
    report = run_preflight(
        model_count=3,
        model_bytes=25,
        total_model_bytes=75,
        limits=ResourceLimits(
            max_models=2,
            max_model_bytes=20,
            max_total_model_bytes=60,
            min_free_disk_bytes=0,
        ),
    )

    assert report.ok is False
    assert {finding.code for finding in report.findings} == {
        "too_many_models",
        "model_too_large",
        "panel_too_large",
    }


def test_preflight_validates_limits_and_finding_severity():
    with pytest.raises(ValueError):
        ResourceLimits(max_models=0)
    with pytest.raises(ValueError):
        PreflightFinding("x", "bad", severity="info")
