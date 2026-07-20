import numpy as np
import pytest

from llmcompress.diagnostics import diagnose_tensor


def test_diagnose_tensor_reports_shape_free_statistics():
    d = diagnose_tensor(np.eye(4, dtype=np.float32))
    assert d.parameters == 16
    assert 0.0 <= d.sign_balance_positive <= 1.0
    assert d.effective_rank > 0.0


def test_diagnose_tensor_rejects_empty():
    with pytest.raises(ValueError):
        diagnose_tensor(np.array([], dtype=np.float32))
