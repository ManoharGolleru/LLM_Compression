import numpy as np

from llmcompress.representations import AdditiveBinaryBases, SymmetricUniformQuantizer


def test_binary_basis_shape_and_accounting():
    w = np.array([[-1.0, 2.0], [3.0, -4.0]], dtype=np.float32)
    fit = AdditiveBinaryBases(1).fit(w)
    assert fit.reconstructed.shape == w.shape
    assert fit.account.total_bytes > 0
    assert fit.metadata["bases"] == 1


def test_uniform_quantizer_is_deterministic():
    w = np.linspace(-1, 1, 17, dtype=np.float32)
    a = SymmetricUniformQuantizer(4).fit(w)
    b = SymmetricUniformQuantizer(4).fit(w)
    np.testing.assert_array_equal(a.reconstructed, b.reconstructed)
    assert a.account.total_bytes == b.account.total_bytes
