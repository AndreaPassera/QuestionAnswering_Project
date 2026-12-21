from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from extensions.hybrid_retrieval.e5_reranker import E5Reranker, _average_pool


# ---------------------------------------------------------------------------
# Deterministic lightweight mocks (no HuggingFace download needed)
# ---------------------------------------------------------------------------

VOCAB: dict[str, int] = {
    "[PAD]": 0,
    "alpha": 1,
    "beta": 2,
    "gamma": 3,
    "delta": 4,
}

# Orthogonal 4D unit vectors; PAD deliberately holds garbage (999.0)
EMBEDDING_TABLE = torch.tensor(
    [
        [999.0, 999.0, 999.0, 999.0],  # 0: [PAD]
        [1.0, 0.0, 0.0, 0.0],          # 1: alpha
        [0.0, 1.0, 0.0, 0.0],          # 2: beta
        [0.0, 0.0, 1.0, 0.0],          # 3: gamma
        [0.0, 0.0, 0.0, 1.0],          # 4: delta
    ],
    dtype=torch.float32,
)


class FakeTensorDict(dict):
    """Dict of tensors mimicking HuggingFace BatchEncoding."""


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        texts: list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 512,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        assert isinstance(texts, list), "Tokenizer should receive a list[str]"
        self.calls.append(
            {
                "texts": list(texts),
                "padding": padding,
                "truncation": truncation,
                "max_length": max_length,
                "return_tensors": return_tensors,
            }
        )

        token_lists: list[list[int]] = []
        for text in texts:
            words = text.lower().replace(",", " ").replace(":", " ").split()
            ids = [VOCAB[w] for w in words if w in VOCAB]
            if not ids:
                ids = [VOCAB["delta"]]
            token_lists.append(ids[:max_length])

        seq_len = max(len(ids) for ids in token_lists)
        padded_ids = []
        masks = []
        for ids in token_lists:
            pad_len = seq_len - len(ids)
            padded_ids.append(ids + [0] * pad_len)
            masks.append([1] * len(ids) + [0] * pad_len)

        return FakeTensorDict(
            {
                "input_ids": torch.tensor(padded_ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }
        )


class FakeModel:
    def __init__(self) -> None:
        self.to_calls: list[dict[str, Any]] = []
        self.eval_called: bool = False
        self.forward_calls: int = 0
        self.inference_mode_states: list[bool] = []
        self.dtype: torch.dtype = torch.float32

    def to(self, *args: Any, **kwargs: Any) -> "FakeModel":
        self.to_calls.append({"args": args, "kwargs": kwargs})
        if "dtype" in kwargs and kwargs["dtype"] is not None:
            self.dtype = kwargs["dtype"]
        return self

    def eval(self) -> "FakeModel":
        self.eval_called = True
        return self

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> SimpleNamespace:
        self.forward_calls += 1
        self.inference_mode_states.append(torch.is_inference_mode_enabled())
        hidden = EMBEDDING_TABLE[input_ids.cpu()].to(dtype=self.dtype)
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.fixture
def patched_reranker(monkeypatch: pytest.MonkeyPatch):
    """Factory fixture that creates an E5Reranker backed by FakeTokenizer/FakeModel."""

    def _make(**kwargs: Any) -> tuple[E5Reranker, FakeTokenizer, FakeModel]:
        fake_tok = FakeTokenizer()
        fake_mod = FakeModel()
        monkeypatch.setattr(
            "extensions.hybrid_retrieval.e5_reranker.AutoTokenizer.from_pretrained",
            lambda name: fake_tok,
        )
        monkeypatch.setattr(
            "extensions.hybrid_retrieval.e5_reranker.AutoModel.from_pretrained",
            lambda name: fake_mod,
        )
        kwargs.setdefault("device", "cpu")
        reranker = E5Reranker(**kwargs)
        return reranker, fake_tok, fake_mod

    return _make


# ---------------------------------------------------------------------------
# 1. _average_pool
# ---------------------------------------------------------------------------

def test_average_pool_ignores_padding_and_nan() -> None:
    hidden = torch.tensor(
        [
            [[2.0, 4.0], [4.0, 6.0], [float("nan"), 999.0]],
            [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.long)

    pooled = _average_pool(hidden, mask)

    expected = torch.tensor([[3.0, 5.0], [2.0, 2.0]], dtype=torch.float32)
    assert pooled.shape == (2, 2)
    assert torch.allclose(pooled, expected)


def test_average_pool_all_zero_mask_returns_zeros_without_nan() -> None:
    hidden = torch.tensor([[[5.0, -3.0], [1.0, 2.0]]], dtype=torch.float32)
    mask = torch.tensor([[0, 0]], dtype=torch.long)

    pooled = _average_pool(hidden, mask)

    assert not torch.isnan(pooled).any()
    assert torch.allclose(pooled, torch.zeros((1, 2), dtype=torch.float32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_average_pool_preserves_dtype(dtype: torch.dtype) -> None:
    hidden = torch.ones((2, 3, 4), dtype=dtype)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.long)

    pooled = _average_pool(hidden, mask)

    assert pooled.dtype == dtype


# ---------------------------------------------------------------------------
# 2. E5Reranker.__init__
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_batch_size", [0, -4])
def test_init_rejects_invalid_batch_size(
    patched_reranker, bad_batch_size: int
) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        patched_reranker(batch_size=bad_batch_size)


@pytest.mark.parametrize("bad_max_length", [0, -16])
def test_init_rejects_invalid_max_length(
    patched_reranker, bad_max_length: int
) -> None:
    with pytest.raises(ValueError, match="max_length"):
        patched_reranker(max_length=bad_max_length)


def test_init_calls_eval_and_skips_fp16_on_cpu(patched_reranker) -> None:
    reranker, _, fake_mod = patched_reranker(device="cpu", use_fp16=True)

    assert reranker.device == "cpu"
    assert fake_mod.eval_called is True
    assert fake_mod.to_calls[-1]["kwargs"] == {"device": "cpu"}


def test_init_applies_fp16_on_cuda(patched_reranker) -> None:
    reranker, _, fake_mod = patched_reranker(device="cuda:0", use_fp16=True)

    assert reranker.device == "cuda:0"
    assert fake_mod.eval_called is True
    assert fake_mod.to_calls[-1]["kwargs"] == {
        "device": "cuda:0",
        "dtype": torch.float16,
    }


# ---------------------------------------------------------------------------
# 3. E5Reranker.encode
# ---------------------------------------------------------------------------

def test_encode_empty_returns_empty_float32_without_model_call(
    patched_reranker,
) -> None:
    reranker, fake_tok, fake_mod = patched_reranker()

    embs = reranker.encode([])

    assert embs.shape == (0, 0)
    assert embs.dtype == torch.float32
    assert len(fake_tok.calls) == 0
    assert fake_mod.forward_calls == 0


def test_encode_rejects_single_string(patched_reranker) -> None:
    reranker, _, _ = patched_reranker()

    with pytest.raises(TypeError, match="sequence of strings"):
        reranker.encode("query: alpha")


def test_encode_batches_normalizes_and_uses_inference_mode(
    patched_reranker,
) -> None:
    reranker, fake_tok, fake_mod = patched_reranker(batch_size=2, max_length=128)
    texts = (
        "passage: alpha",
        "passage: alpha beta",
        "passage: beta",
        "passage: gamma",
        "passage: delta",
    )  # tuple on purpose to verify Sequence[str] handling

    embs = reranker.encode(texts)

    assert embs.shape == (5, 4)
    assert embs.dtype == torch.float32
    assert embs.device.type == "cpu"

    # 5 texts with batch_size=2 -> 3 forward passes (2, 2, 1)
    assert fake_mod.forward_calls == 3
    assert [len(call["texts"]) for call in fake_tok.calls] == [2, 2, 1]
    assert all(call["max_length"] == 128 for call in fake_tok.calls)
    assert all(fake_mod.inference_mode_states)

    # Every row must be L2-normalized
    norms = torch.linalg.norm(embs, dim=1)
    assert torch.allclose(norms, torch.ones(5))

    # Row 1 ("alpha beta") should be [1/sqrt(2), 1/sqrt(2), 0, 0]
    expected_row1 = torch.tensor([0.5**0.5, 0.5**0.5, 0.0, 0.0])
    assert torch.allclose(embs[1], expected_row1, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. E5Reranker.score_passages
# ---------------------------------------------------------------------------

def test_score_passages_empty_returns_empty_list(patched_reranker) -> None:
    reranker, fake_tok, _ = patched_reranker()

    assert reranker.score_passages("alpha", []) == []
    assert len(fake_tok.calls) == 0


def test_score_passages_rejects_single_string(patched_reranker) -> None:
    reranker, _, _ = patched_reranker()

    with pytest.raises(TypeError, match="sequence of strings"):
        reranker.score_passages("alpha", "alpha beta")


def test_score_passages_prefixes_and_computes_cosine_similarity(
    patched_reranker,
) -> None:
    reranker, fake_tok, _ = patched_reranker()

    scores = reranker.score_passages("alpha", ["alpha", "alpha beta", "gamma"])

    assert fake_tok.calls[0]["texts"] == ["query: alpha"]
    assert fake_tok.calls[1]["texts"] == [
        "passage: alpha",
        "passage: alpha beta",
        "passage: gamma",
    ]
    assert scores == pytest.approx([1.0, 0.5**0.5, 0.0], abs=1e-5)


def test_score_passages_single_item_returns_list(patched_reranker) -> None:
    reranker, _, _ = patched_reranker()

    scores = reranker.score_passages("beta", ["beta"])

    assert isinstance(scores, list)
    assert scores == pytest.approx([1.0], abs=1e-5)


# ---------------------------------------------------------------------------
# 5. E5Reranker.rerank
# ---------------------------------------------------------------------------

def test_rerank_edge_cases(patched_reranker) -> None:
    reranker, fake_tok, _ = patched_reranker()
    sample = [{"doc_id": "d1", "title": "alpha", "text": "alpha", "score": 5.0}]

    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank("alpha", sample, top_k=-1)

    assert reranker.rerank("alpha", [], top_k=5) == []
    assert reranker.rerank("alpha", sample, top_k=0) == []
    assert len(fake_tok.calls) == 0


def test_rerank_kirag_formatting_vs_raw_text(patched_reranker) -> None:
    reranker, fake_tok, _ = patched_reranker()
    candidates = [
        {"doc_id": "d1", "title": "alpha", "text": "beta", "score": 1.0},
    ]

    reranker.rerank("alpha", candidates, use_kirag_format=True)
    assert fake_tok.calls[1]["texts"] == ["passage: title: alpha, context: beta"]

    fake_tok.calls.clear()
    reranker.rerank("alpha", candidates, use_kirag_format=False)
    assert fake_tok.calls[1]["texts"] == ["passage: beta"]


def test_rerank_does_not_mutate_input_and_preserves_metadata(
    patched_reranker,
) -> None:
    reranker, _, _ = patched_reranker()
    candidates = [
        {"doc_id": "d1", "title": "gamma", "text": "gamma", "score": 10.0, "extra": "x"},
        {"doc_id": "d2", "title": "alpha", "text": "alpha", "score": 2.0, "extra": "y"},
    ]
    snapshot = deepcopy(candidates)

    results = reranker.rerank("alpha", candidates, scoring_mode="e5_only")

    # Input candidates must remain untouched
    assert candidates == snapshot

    # d2 matches "alpha" semantically (cosine=1.0) so it moves to rank #1
    assert [r["doc_id"] for r in results] == ["d2", "d1"]
    assert results[0]["extra"] == "y"
    assert results[0]["orig_rank"] == 2
    assert results[0]["bm25_score"] == pytest.approx(2.0)
    assert results[0]["e5_score"] == pytest.approx(1.0, abs=1e-5)
    assert results[0]["hybrid_score"] == pytest.approx(1.0, abs=1e-5)

    assert results[1]["orig_rank"] == 1
    assert results[1]["bm25_score"] == pytest.approx(10.0)
    assert results[1]["e5_score"] == pytest.approx(0.0, abs=1e-5)


def test_rerank_handles_missing_or_none_scores_and_custom_keys(
    patched_reranker,
) -> None:
    reranker, _, _ = patched_reranker()
    candidates = [
        {"id": "1", "doc_title": "gamma", "body": "gamma"},
        {"id": "2", "doc_title": "alpha", "body": "alpha", "bm25": None},
    ]

    results = reranker.rerank(
        "alpha",
        candidates,
        scoring_mode="linear",
        alpha=0.5,
        title_key="doc_title",
        text_key="body",
        score_key="bm25",
    )

    assert [r["id"] for r in results] == ["2", "1"]
    assert all(r["bm25_score"] == 0.0 for r in results)


def test_rerank_scoring_modes_and_top_k_slicing(patched_reranker) -> None:
    reranker, _, _ = patched_reranker()
    # BM25 order: d1 (10.0) > d2 (5.0) > d3 (1.0)
    # E5 order for query "alpha": d3 (1.0) > d2 (0.707) > d1 (0.0)
    candidates = [
        {"doc_id": "d1", "title": "gamma", "text": "gamma", "score": 10.0},
        {"doc_id": "d2", "title": "alpha", "text": "beta", "score": 5.0},
        {"doc_id": "d3", "title": "alpha", "text": "alpha", "score": 1.0},
    ]

    # Pure E5 promotes d3 to #1 and slices to top_k=2
    res_e5 = reranker.rerank("alpha", candidates, top_k=2, scoring_mode="e5_only")
    assert [r["doc_id"] for r in res_e5] == ["d3", "d2"]

    # Linear with alpha=0.9 heavily favors BM25 -> d1 stays #1
    res_lin_bm25 = reranker.rerank(
        "alpha", candidates, scoring_mode="linear", alpha=0.9
    )
    assert res_lin_bm25[0]["doc_id"] == "d1"

    # Linear with alpha=0.1 heavily favors E5 -> d3 wins
    res_lin_e5 = reranker.rerank(
        "alpha", candidates, scoring_mode="linear", alpha=0.1
    )
    assert res_lin_e5[0]["doc_id"] == "d3"

    # RRF: d1 has ranks (1, 3), d2 has (2, 2), d3 has (3, 1).
    # With k=10: 1/11 + 1/13 = 0.16783 > 2/12 = 0.16667 -> d1 & d3 beat d2
    res_rrf = reranker.rerank("alpha", candidates, scoring_mode="rrf", rrf_k=10)
    assert res_rrf[-1]["doc_id"] == "d2"
    assert res_rrf[0]["hybrid_score"] == pytest.approx(1 / 11 + 1 / 13)

    # top_k larger than candidate count returns all candidates cleanly
    res_large_k = reranker.rerank("alpha", candidates, top_k=10)
    assert len(res_large_k) == 3


# ---------------------------------------------------------------------------
# 6. Embedding cache (doc_id + use_kirag_format)
# ---------------------------------------------------------------------------

def test_cache_full_hit_and_fp16_storage(patched_reranker) -> None:
    reranker, fake_tok, fake_mod = patched_reranker(
        batch_size=32, enable_cache=True
    )
    candidates = [
        {"doc_id": "d1", "title": "alpha", "text": "alpha", "score": 2.0},
        {"doc_id": "d2", "title": "gamma", "text": "gamma", "score": 1.0},
    ]

    # First call: encodes query + both passages
    res1 = reranker.rerank("alpha", candidates, scoring_mode="e5_only")
    assert fake_mod.forward_calls == 2
    assert reranker.cache_hits == 0
    assert reranker.cache_misses == 2

    for doc_id in ("d1", "d2"):
        cached = reranker._doc_cache[(doc_id, True)]
        assert cached.dtype == torch.float16
        assert cached.device.type == "cpu"
        assert cached.shape == (4,)

    # Second call with same query: only query is encoded, scores are bit-identical
    fake_tok.calls.clear()
    fake_mod.forward_calls = 0
    res2 = reranker.rerank("alpha", candidates, scoring_mode="e5_only")
    assert fake_mod.forward_calls == 1
    assert len(fake_tok.calls) == 1
    assert fake_tok.calls[0]["texts"] == ["query: alpha"]
    assert reranker.cache_hits == 2
    assert reranker.cache_misses == 2
    assert [r["e5_score"] for r in res2] == [r["e5_score"] for r in res1]

    # Third call with a different query: passages still come from cache
    fake_tok.calls.clear()
    fake_mod.forward_calls = 0
    res3 = reranker.rerank("gamma", candidates, scoring_mode="e5_only")
    assert fake_mod.forward_calls == 1
    assert [r["doc_id"] for r in res3] == ["d2", "d1"]
    assert reranker.cache_hits == 4
    assert reranker.cache_misses == 2


def test_cache_partial_hit_encodes_only_missing_and_preserves_order(
    patched_reranker,
) -> None:
    reranker, fake_tok, fake_mod = patched_reranker(enable_cache=True)
    initial = [
        {"doc_id": "d1", "title": "alpha", "text": "alpha", "score": 1.0},
        {"doc_id": "d2", "title": "gamma", "text": "gamma", "score": 1.0},
    ]
    reranker.rerank("alpha", initial, scoring_mode="e5_only")

    fake_tok.calls.clear()
    fake_mod.forward_calls = 0
    mixed = [
        {"doc_id": "d3", "title": "beta", "text": "beta", "score": 1.0},
        {"doc_id": "d1", "title": "alpha", "text": "alpha", "score": 1.0},
        {"doc_id": "d4", "title": "delta", "text": "delta", "score": 1.0},
    ]
    res = reranker.rerank("alpha", mixed, scoring_mode="e5_only")

    assert fake_mod.forward_calls == 2
    assert fake_tok.calls[0]["texts"] == ["query: alpha"]
    assert fake_tok.calls[1]["texts"] == [
        "passage: title: beta, context: beta",
        "passage: title: delta, context: delta",
    ]
    assert reranker.cache_hits == 1
    assert reranker.cache_misses == 4
    assert [r["doc_id"] for r in res] == ["d1", "d3", "d4"]
    assert res[0]["orig_rank"] == 2
    assert res[0]["e5_score"] == pytest.approx(1.0, abs=1e-5)


def test_cache_separates_kirag_format_flag(patched_reranker) -> None:
    reranker, _, _ = patched_reranker(enable_cache=True)
    candidates = [
        {"doc_id": "d1", "title": "alpha", "text": "gamma", "score": 1.0},
    ]

    res_kirag = reranker.rerank(
        "alpha", candidates, scoring_mode="e5_only", use_kirag_format=True
    )
    res_raw = reranker.rerank(
        "alpha", candidates, scoring_mode="e5_only", use_kirag_format=False
    )

    assert ("d1", True) in reranker._doc_cache
    assert ("d1", False) in reranker._doc_cache
    assert reranker.cache_hits == 0
    assert reranker.cache_misses == 2
    assert res_kirag[0]["e5_score"] == pytest.approx(0.5**0.5, abs=1e-3)
    assert res_raw[0]["e5_score"] == pytest.approx(0.0, abs=1e-5)


def test_cache_deduplicates_duplicate_doc_ids_in_single_batch(
    patched_reranker,
) -> None:
    reranker, fake_tok, _ = patched_reranker(enable_cache=True)
    candidates = [
        {"doc_id": "d1", "title": "alpha", "text": "alpha", "score": 1.0},
        {"doc_id": "d2", "title": "gamma", "text": "gamma", "score": 5.0},
        {"doc_id": "d1", "title": "alpha", "text": "alpha", "score": 2.0},
    ]

    res = reranker.rerank("alpha", candidates, scoring_mode="e5_only")

    # pending_keys encodes d1 only once even though it appears twice in the batch
    assert fake_tok.calls[1]["texts"] == [
        "passage: title: alpha, context: alpha",
        "passage: title: gamma, context: gamma",
    ]
    assert len(reranker._doc_cache) == 2
    assert reranker.cache_hits == 0
    # Note: cache_misses counts each lookup against _doc_cache (d1, d2, d1 -> 3)
    assert reranker.cache_misses == 3
    assert [r["doc_id"] for r in res] == ["d1", "d1", "d2"]
    assert res[0]["e5_score"] == pytest.approx(1.0, abs=1e-5)
    assert res[1]["e5_score"] == pytest.approx(1.0, abs=1e-5)
    assert res[2]["e5_score"] == pytest.approx(0.0, abs=1e-5)


def test_cache_fallback_for_missing_doc_id_and_custom_key(
    patched_reranker,
) -> None:
    reranker, fake_tok, _ = patched_reranker(enable_cache=True)
    candidates = [
        {"doc_id": "d1", "title": "alpha", "text": "alpha", "score": 1.0},
        {"title": "beta", "text": "beta", "score": 1.0},
        {"doc_id": None, "title": "gamma", "text": "gamma", "score": 1.0},
    ]

    reranker.rerank("alpha", candidates)
    assert len(reranker._doc_cache) == 1
    assert reranker.cache_hits == 0
    assert reranker.cache_misses == 1

    fake_tok.calls.clear()
    reranker.rerank("alpha", candidates)
    # Only candidates without doc_id are re-encoded
    assert fake_tok.calls[1]["texts"] == [
        "passage: title: beta, context: beta",
        "passage: title: gamma, context: gamma",
    ]
    assert reranker.cache_hits == 1
    assert reranker.cache_misses == 1

    reranker.clear_cache()
    custom_candidates = [
        {"custom_id": "c1", "title": "delta", "text": "delta", "score": 1.0},
    ]
    reranker.rerank("delta", custom_candidates, doc_id_key="custom_id")
    assert ("c1", True) in reranker._doc_cache


def test_cache_disabled_skips_storage_and_always_reencodes(
    patched_reranker,
) -> None:
    reranker, _, fake_mod = patched_reranker(enable_cache=False)
    candidates = [
        {"doc_id": "d1", "title": "alpha", "text": "alpha", "score": 1.0},
    ]

    reranker.rerank("alpha", candidates)
    fake_mod.forward_calls = 0
    reranker.rerank("alpha", candidates)

    assert fake_mod.forward_calls == 2
    assert reranker._doc_cache == {}
    assert reranker.cache_hits == 0
    assert reranker.cache_misses == 0


def test_cache_clear_resets_store_and_counters(patched_reranker) -> None:
    reranker, _, fake_mod = patched_reranker(enable_cache=True)
    candidates = [
        {"doc_id": "d1", "title": "alpha", "text": "alpha", "score": 1.0},
    ]

    reranker.rerank("alpha", candidates)
    reranker.rerank("alpha", candidates)
    assert len(reranker._doc_cache) == 1
    assert reranker.cache_hits == 1
    assert reranker.cache_misses == 1

    reranker.clear_cache()
    assert reranker._doc_cache == {}
    assert reranker.cache_hits == 0
    assert reranker.cache_misses == 0

    fake_mod.forward_calls = 0
    reranker.rerank("alpha", candidates)
    assert fake_mod.forward_calls == 2
    assert reranker.cache_hits == 0
    assert reranker.cache_misses == 1


def test_encode_passages_with_cache_edge_cases(patched_reranker) -> None:
    reranker, _, fake_mod = patched_reranker(enable_cache=True)

    with pytest.raises(TypeError, match="sequence of strings"):
        reranker._encode_passages_with_cache("passage: alpha", [("d1", True)])

    with pytest.raises(ValueError, match="same length"):
        reranker._encode_passages_with_cache(
            ["passage: alpha", "passage: beta"], [("d1", True)]
        )

    empty = reranker._encode_passages_with_cache([], [])
    assert empty.shape == (0, 0)
    assert empty.dtype == torch.float32
    assert fake_mod.forward_calls == 0