import pytest

from llmcompress.formats import FormatRegistry, UnsupportedFormatError


def test_format_registry_labels_experimental_artifact_not_deployable():
    cap = FormatRegistry().capability_for_path("x.llmc-tensor")
    assert cap.can_inspect is True
    assert cap.can_export_deployable is False


def test_format_registry_rejects_unknown_suffix():
    with pytest.raises(UnsupportedFormatError):
        FormatRegistry().capability_for_path("weights.bin")
