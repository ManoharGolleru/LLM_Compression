import json

import numpy as np
from safetensors.numpy import save_file

from llmcompress.experiments import run_safetensors_tensor_experiment


def test_tensor_screen_runs_on_local_hf_safetensors(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "toy-causal", "tie_word_embeddings": True}), encoding="utf-8")
    (model / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    save_file({
        "model.embed_tokens.weight": np.arange(12, dtype=np.float32).reshape(4, 3),
        "layers.0.self_attn.q_proj.weight": np.eye(3, dtype=np.float32),
    }, model / "model.safetensors")
    result = run_safetensors_tensor_experiment(model_dir=model, output_dir=tmp_path / "out", max_tensors=2)
    assert result["protocol"] == "safetensors-tensor-screen/v1"
    assert len(result["results"]) == 2
    assert (tmp_path / "out" / "tensor_screen.report.md").exists()
