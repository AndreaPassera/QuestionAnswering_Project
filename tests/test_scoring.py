"""Unit tests for `extensions.hybrid_retrieval.scoring`.

Covers:
- Min-max normalization edge cases (empty, constant, single-item, negative values).
- 1-based descending rank conversion and tie-breaking determinism.
- Input validation and all three scoring strategies (`e5_only`, `rrf`, `linear`).
"""

import pytest

from extensions.hybrid_retrieval.scoring import (
    VALID_SCORING_MODES,
    _minmax_normalize,
    _scores_to_ranks,
    compute_hybrid_scores,
)


def test_minmax_normalize_standard_and_negative_values():
    assert _minmax_normalize([2.0, 4.0, 6.0]) == pytest.approx([0.0, 0.5, 1.0])
    assert _minmax_normalize([-2.0, 0.0, 2.0]) == pytest.approx([0.0, 0.5, 1.0])


def test_minmax_normalize_edge_cases():
    assert _minmax_normalize([]) == []
    assert _minmax_normalize([5.0]) == [0.0]
    assert _minmax_normalize([3.5, 3.5, 3.5]) == [0.0, 0.0, 0.0]


def test_scores_to_ranks_aligned_to_input_order():
    assert _scores_to_ranks([]) == []
    assert _scores_to_ranks([10.0, 40.0, 20.0, 30.0]) == [4, 1, 3, 2]


def test_scores_to_ranks_ties_preserve_input_order():
    assert _scores_to_ranks([5.0, 5.0, 1.0]) == [1, 2, 3]


def test_compute_hybrid_scores_validation_errors():
    with pytest.raises(ValueError, match="Invalid scoring mode"):
        compute_hybrid_scores([1.0], [1.0], mode="bm25_only")

    with pytest.raises(ValueError, match="Invalid alpha"):
        compute_hybrid_scores([1.0], [1.0], mode="linear", alpha=-0.1)

    with pytest.raises(ValueError, match="Invalid alpha"):
        compute_hybrid_scores([1.0], [1.0], mode="linear", alpha=1.1)

    with pytest.raises(ValueError, match="Invalid rrf_k"):
        compute_hybrid_scores([1.0], [1.0], mode="rrf", rrf_k=0)

    with pytest.raises(ValueError, match="Invalid rrf_k"):
        compute_hybrid_scores([1.0], [1.0], mode="rrf", rrf_k=-5)

    with pytest.raises(ValueError, match="same length"):
        compute_hybrid_scores([1.0, 2.0], [1.0], mode="e5_only")


@pytest.mark.parametrize("mode", VALID_SCORING_MODES)
def test_compute_hybrid_scores_empty_inputs(mode):
    assert compute_hybrid_scores([], [], mode=mode) == []


def test_e5_only_ignores_bm25_and_returns_floats():
    scores = compute_hybrid_scores([100, 1, 50], [2, 9, 5], mode="e5_only")
    assert scores == [2.0, 9.0, 5.0]
    assert all(isinstance(s, float) for s in scores)


def test_rrf_formula_and_ranking():
    bm25 = [30.0, 20.0, 10.0]  # ranks: [1, 2, 3]
    e5 = [0.1, 0.9, 0.5]       # ranks: [3, 1, 2]

    scores = compute_hybrid_scores(bm25, e5, mode="rrf", rrf_k=10)
    expected = [
        (1.0 / 11) + (1.0 / 13),
        (1.0 / 12) + (1.0 / 11),
        (1.0 / 13) + (1.0 / 12),
    ]
    assert scores == pytest.approx(expected)
    # Doc 1 (rank 2 in BM25, rank 1 in E5) should win overall
    assert scores[1] > scores[0] > scores[2]


def test_linear_extremes_and_weighted_blend():
    bm25 = [0.0, 5.0, 10.0]  # norm: [0.0, 0.5, 1.0]
    e5 = [1.0, 0.5, 0.0]     # norm: [1.0, 0.5, 0.0]

    assert compute_hybrid_scores(bm25, e5, mode="linear", alpha=1.0) == pytest.approx(
        [0.0, 0.5, 1.0]
    )
    assert compute_hybrid_scores(bm25, e5, mode="linear", alpha=0.0) == pytest.approx(
        [1.0, 0.5, 0.0]
    )
    assert compute_hybrid_scores(bm25, e5, mode="linear", alpha=0.3) == pytest.approx(
        [0.7, 0.5, 0.3]
    )


def test_linear_with_constant_scores_avoids_nan():
    bm25 = [4.0, 4.0, 4.0]   # norm: [0.0, 0.0, 0.0]
    e5 = [0.0, 0.5, 1.0]     # norm: [0.0, 0.5, 1.0]

    scores = compute_hybrid_scores(bm25, e5, mode="linear", alpha=0.4)
    assert scores == pytest.approx([0.0, 0.3, 0.6])