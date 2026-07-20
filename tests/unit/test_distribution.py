import numpy as np
import pytest

from llmcompress.evaluation import compare_logits


def test_compare_logits_identical_distribution():
    logits = np.array([[1.0, 2.0, 0.0], [3.0, -1.0, 0.5]])
    m = compare_logits(logits, logits, topk=2)
    assert m.mean_kl == pytest.approx(0.0)
    assert m.top1_agreement == 1.0
    assert m.centered_logit_cosine == pytest.approx(1.0)


def test_compare_logits_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        compare_logits(np.zeros((2, 3)), np.zeros((2, 4)))
