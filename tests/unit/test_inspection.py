import json

from llmcompress.inspection import inspect_path


def test_safetensors_header_inspection(tmp_path):
    header = {"x": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}, "__metadata__": {"format": "pt"}}
    raw = json.dumps(header).encode()
    path = tmp_path / "m.safetensors"
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + (b"0" * 24))
    got = inspect_path(path)
    assert got.input_format == "safetensors"
    assert got.parameter_count == 6
    assert got.tensors[0].name == "x"
