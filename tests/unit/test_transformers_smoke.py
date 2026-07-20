import json

from llmcompress.experiments import run_transformers_qwen_smoke


def test_qwen_smoke_dry_run_writes_exact_transformers_script(tmp_path):
    result = run_transformers_qwen_smoke(output_dir=tmp_path / "qwen", dry_run=True)
    script = (tmp_path / "qwen" / "qwen_transformers_smoke.py").read_text()
    assert result["status"] == "dry_run"
    assert "AutoTokenizer.from_pretrained" in script
    assert "AutoModelForCausalLM.from_pretrained" in script
    assert "Qwen/Qwen3-0.6B" in script
    payload = json.loads((tmp_path / "qwen" / "qwen_smoke.json").read_text())
    assert payload["model_id"] == "Qwen/Qwen3-0.6B"
