from typing import Sequence

VALID_SCORING_MODES = ("e5_only", "rrf", "linear")


def _minmax_normalize(scores: Sequence[float]) -> list[float]:
    """Normalize a sequence of scores into [0.0, 1.0].

    If all scores are equal (max == min), returns a list of 0.0 values
    to avoid division by zero.
    """
    if len(scores) == 0:
        return []

    min_score = float(min(scores))
    max_score = float(max(scores))
    span = max_score - min_score

    if span == 0.0:
        return [0.0] * len(scores)

    return [(float(s) - min_score) / span for s in scores]


def _scores_to_ranks(scores: Sequence[float]) -> list[int]:
    """Convert raw scores into 1-based descending ranks (highest score -> rank 1)."""
    idx_scores = [(i, scores[i]) for i in range(len(scores))]
    sorted_scores = sorted(idx_scores, key=lambda x: x[1], reverse=True)

    ranks = [0] * len(sorted_scores)
    for i in range(len(sorted_scores)):
        pos = sorted_scores[i][0]
        ranks[pos] = i + 1

    return ranks


def compute_hybrid_scores(
    bm25_scores: Sequence[float],
    e5_scores: Sequence[float],
    mode: str = "e5_only",
    alpha: float = 0.5,
    rrf_k: int = 60,
) -> list[float]:
    """Combine BM25 and E5 scores according to the selected scoring strategy.

    Args:
        bm25_scores: Lexical BM25 scores aligned with candidate documents.
        e5_scores: Semantic E5 similarity scores aligned with candidate documents.
        mode: Scoring strategy (`"e5_only"`, `"rrf"`, or `"linear"`).
        alpha: BM25 weight in [0.0, 1.0] used by `"linear"` mode
            (E5 receives weight `1.0 - alpha`).
        rrf_k: Positive smoothing constant used by `"rrf"` mode.

    Returns:
        Combined float scores aligned with the input candidate order.

    Raises:
        ValueError: If `mode`, `alpha`, `rrf_k`, or input lengths are invalid.
    """
    if mode not in VALID_SCORING_MODES:
        raise ValueError(
            f"Invalid scoring mode '{mode}'. Expected one of {VALID_SCORING_MODES}."
        )

    if not (0.0 <= alpha <= 1.0):
        raise ValueError(
            f"Invalid alpha value {alpha}. Expected 0.0 <= alpha <= 1.0."
        )

    if rrf_k <= 0:
        raise ValueError(f"Invalid rrf_k value {rrf_k}. Expected rrf_k > 0.")

    if len(bm25_scores) != len(e5_scores):
        raise ValueError(
            "Scoring lists must have the same length, "
            f"got {len(bm25_scores)} and {len(e5_scores)}."
        )
    
    #Lists have the same length  
    if len(bm25_scores) == 0:
        return []

    if mode == "e5_only":
        return [float(s) for s in e5_scores]

    if mode == "rrf":
        bm25_ranks = _scores_to_ranks(bm25_scores)
        e5_ranks = _scores_to_ranks(e5_scores)
        return [
            (1.0 / (rrf_k + bm25_ranks[i])) + (1.0 / (rrf_k + e5_ranks[i]))
            for i in range(len(e5_scores))
        ]

    # mode == "linear"
    bm25_norm = _minmax_normalize(bm25_scores)
    e5_norm = _minmax_normalize(e5_scores)
    w_bm25 = float(alpha)
    w_e5 = 1.0 - w_bm25
    return [
        (w_bm25 * bm25_norm[i]) + (w_e5 * e5_norm[i])
        for i in range(len(e5_scores))
    ]