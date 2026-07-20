import json

from llmcompress.api import run_synthetic_frontier


def test_synthetic_frontier_writes_multi_distribution_outputs(tmp_path):
    result = run_synthetic_frontier(output_dir=tmp_path / "frontier", kinds=("gaussian", "outlier"), seeds=(0, 1), rows=8, cols=8)
    assert len(result["results"]) == 4
    assert result["scope"].startswith("synthetic matrices only")
    payload = json.loads((tmp_path / "frontier" / "frontier.json").read_text())
    assert payload["protocol"] == "synthetic-frontier/v1"
    assert (tmp_path / "frontier" / "frontier.report.md").exists()
