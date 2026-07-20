import json
import subprocess
import sys


def test_synthetic_screen_cli_writes_ledger(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    out = subprocess.check_output([sys.executable, "-m", "llmcompress.cli.main", "synthetic-screen", "--rows", "8", "--cols", "8", "--ledger", str(ledger)])
    data = json.loads(out)
    assert data["scores"]
    assert ledger.exists()
