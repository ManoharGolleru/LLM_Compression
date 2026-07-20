import json

from llmcompress.api import run_synthetic_experiment


def test_synthetic_experiment_writes_verified_artifacts(tmp_path):
    result = run_synthetic_experiment(output_dir=tmp_path / "run", kind="gaussian", rows=8, cols=8, seed=0)
    assert result["round_trip_ok"] is True
    assert (tmp_path / "run" / "candidate.llmc-tensor").exists()
    payload = json.loads((tmp_path / "run" / "compression.json").read_text())
    assert payload["artifact"]["deployable"] is False
    assert (tmp_path / "run" / "report.json").exists()
    assert (tmp_path / "run" / "report.md").exists()
