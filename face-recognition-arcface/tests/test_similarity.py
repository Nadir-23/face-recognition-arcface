import numpy as np
import pytest

from src.similarity import cosine_similarity, is_match


def test_identical_vectors():
    v = np.random.rand(512)
    assert cosine_similarity(v, v) == pytest.approx(1.0)


def test_opposite_vectors():
    v = np.random.rand(512)
    assert cosine_similarity(v, -v) == pytest.approx(-1.0)


def test_orthogonal_vectors():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_scale_invariance():
    a, b = np.random.rand(512), np.random.rand(512)
    assert cosine_similarity(a, b) == pytest.approx(cosine_similarity(5 * a, 0.1 * b))


def test_zero_vector_raises():
    with pytest.raises(ValueError):
        cosine_similarity(np.zeros(4), np.ones(4))


def test_threshold():
    assert is_match(0.5, 0.4)
    assert not is_match(0.3, 0.4)
