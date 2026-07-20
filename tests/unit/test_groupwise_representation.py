import numpy as np

from llmcompress.representations import GroupwiseSymmetricUniformQuantizer, SymmetricUniformQuantizer


def test_groupwise_quantizer_accounts_for_multiple_scales():
    w = np.vstack([np.linspace(-1, 1, 8), np.linspace(-10, 10, 8)]).astype(np.float32)
    fit = GroupwiseSymmetricUniformQuantizer(4, group_size=4).fit(w)
    assert fit.reconstructed.shape == w.shape
    assert fit.metadata["scale_count"] == 4
    assert fit.account.metadata_bytes > SymmetricUniformQuantizer(4).fit(w).account.metadata_bytes
