import pytest

from llmcompress.accounting import ByteAccount, EffectiveBits


def test_complete_bpw_includes_metadata():
    assert ByteAccount(10, 2, 3).total_bytes == 15
    assert EffectiveBits(original_parameters=30, complete_bytes=15).bpw == 4.0


def test_effective_bits_rejects_empty_parameter_count():
    with pytest.raises(ValueError):
        _ = EffectiveBits(0, 1).bpw
