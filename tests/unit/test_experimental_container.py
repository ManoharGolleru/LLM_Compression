import numpy as np
import pytest

from llmcompress.accounting import ByteAccount
from llmcompress.containers import pack_tensor_artifact, unpack_tensor_artifact


def test_experimental_tensor_artifact_round_trips(tmp_path):
    original = np.arange(6, dtype=np.float32).reshape(2, 3)
    reconstructed = original + 1
    path = tmp_path / "x.llmc-tensor"
    manifest = pack_tensor_artifact(path, representation="unit", original=original, reconstructed=reconstructed, account=ByteAccount(6, 2, 1))
    loaded_manifest, loaded = unpack_tensor_artifact(path)
    assert manifest == loaded_manifest
    np.testing.assert_array_equal(loaded, reconstructed)
    assert loaded_manifest.deployable is False


def test_experimental_tensor_artifact_rejects_bad_magic(tmp_path):
    path = tmp_path / "bad.llmc-tensor"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        unpack_tensor_artifact(path)
