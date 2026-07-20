import json

from llmcompress.architectures import HuggingFaceDirectoryAdapter, TensorRole


def write_safetensors(path, tensors):
    header = {name: {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + 4]} for offset, (name, shape) in enumerate(tensors)}
    raw = json.dumps(header).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + b"0" * 64)


def test_hf_adapter_reads_metadata_without_model_code(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "tie_word_embeddings": True}), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    write_safetensors(tmp_path / "model.safetensors", [("model.embed_tokens.weight", [2, 3]), ("layers.0.self_attn.q_proj.weight", [3, 3])])
    report = HuggingFaceDirectoryAdapter(tmp_path).inspect()
    assert report.supported is True
    assert report.architecture == "qwen3"
    assert report.parameter_count == 15
    assert report.tensor_roles["model.embed_tokens.weight"] is TensorRole.EMBEDDING
    assert report.tied_embeddings is True
