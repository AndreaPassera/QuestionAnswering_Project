# -*- coding: utf-8 -*-
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import extensions.hybrid_retrieval.offline_rerank_ablation as mod


# ---------------------------------------------------------------------------
# Deterministic reranker double (no HF model download, no GPU)
# ---------------------------------------------------------------------------


class FakeScoreReranker:
    """Scores passages deterministically by keyword bonus + query token overlap."""

    def __init__(self, target_keywords: Optional[dict[str, float]] = None):
        self.target_keywords = target_keywords or {}
        self.enable_cache = True
        self.cache_hits = 0
        self.cache_misses = 0
        self._doc_cache: dict[tuple[str, bool], int] = {}
        self.calls: list[dict] = []

    def score_passages(
        self,
        query: str,
        passages: Sequence[str],
        cache_keys: Optional[Sequence[Optional[tuple[str, bool]]]] = None,
    ) -> list[float]:
        self.calls.append(
            {
                "query": query,
                "n_passages": len(passages),
                "passages": list(passages),
            }
        )
        if cache_keys is not None:
            for key in cache_keys:
                if key is None:
                    continue
                if key in self._doc_cache:
                    self.cache_hits += 1
                else:
                    self.cache_misses += 1
                    self._doc_cache[key] = 1

        q_tokens = set(query.lower().split())
        scores: list[float] = []
        for passage in passages:
            p_low = passage.lower()
            score = 0.0
            for kw, bonus in self.target_keywords.items():
                if kw.lower() in p_low:
                    score += bonus
            score += 0.01 * sum(1 for tok in q_tokens if tok in p_low)
            scores.append(score)
        return scores


def _sample_records() -> list[dict]:
    return [
        {
            "id": "q1",
            "turn": 0,
            "dataset_name": "hotpotqa",
            "question": "Who directed the movie starring Actor X?",
            "missing_facts": [],
            "gold_docs": ["Movie Y", "Director Z"],
            "bm25_query": "Who directed the movie starring Actor X?",
            "e5_query": None,
            "past_doc_ids": [],
            "candidates": [
                {"doc_id": "d1", "title": "Noise 1", "text": "Unrelated text.", "score": 10.0},
                {"doc_id": "d2", "title": "Noise 2", "text": "Another unrelated text.", "score": 9.0},
                {"doc_id": "d3", "title": "Movie Y", "text": "Movie Y stars Actor X.", "score": 8.0},
                {"doc_id": "d4", "title": "Director Z", "text": "Director Z directed Movie Y.", "score": 7.0},
            ],
        },
        {
            "id": "q1",
            "turn": 1,
            "dataset_name": "hotpotqa",
            "question": "Who directed the movie starring Actor X?",
            "missing_facts": [
                {
                    "category": "entity",
                    "target": "Movie Y",
                    "slot": "director",
                    "description": "director of Movie Y",
                }
            ],
            "gold_docs": ["Movie Y", "Director Z"],
            "bm25_query": "Who directed the movie starring Actor X? Movie Y director",
            "e5_query": None,
            "past_doc_ids": ["d1", "d2"],
            "candidates": [
                {"doc_id": "d5", "title": "Noise 3", "text": "Still noise.", "score": 12.0},
                {"doc_id": "d6", "title": "Noise 4", "text": "More noise.", "score": 11.0},
                {"doc_id": "d4", "title": "Director Z", "text": "Director Z directed Movie Y.", "score": 6.0},
            ],
        },
    ]


# ---------------------------------------------------------------------------
# 1. _str_to_bool & parse_args
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("true", True),
        ("TRUE", True),
        (" 1 ", True),
        ("yes", True),
        ("false", False),
        ("False", False),
        ("0", False),
        ("NO", False),
    ],
)
def test_str_to_bool_valid(raw, expected):
    assert mod._str_to_bool(raw) is expected


def test_str_to_bool_invalid():
    with pytest.raises(argparse.ArgumentTypeError):
        mod._str_to_bool("maybe")


def test_parse_args_defaults():
    args = mod.parse_args(["--dump_path", "dumps/a.jsonl"])
    assert args.dump_path == ["dumps/a.jsonl"]
    assert args.top_k == 6
    assert args.bm25_top_k_list == [50]
    assert args.kirag_formats == [True]
    assert args.skip_turn0_options == [False, True]
    assert args.no_e5_fp16 is False
    assert args.no_e5_cache is False
    assert args.max_records is None


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--dump_path", "a.jsonl", "--top_k", "0"],
        ["--dump_path", "a.jsonl", "--bm25_top_k_list", "50", "0"],
        ["--dump_path", "a.jsonl", "--alphas", "-0.1"],
        ["--dump_path", "a.jsonl", "--alphas", "0.5", "1.2"],
        ["--dump_path", "a.jsonl", "--rrf_ks", "0"],
        ["--dump_path", "a.jsonl", "--max_records", "-1"],
    ],
)
def test_parse_args_validation_errors(bad_args):
    with pytest.raises(ValueError):
        mod.parse_args(bad_args)


# ---------------------------------------------------------------------------
# 2. load_dump_records
# ---------------------------------------------------------------------------


def test_load_dump_records_multiple_files_and_max_records(tmp_path: Path):
    f1 = tmp_path / "part1.jsonl"
    f2 = tmp_path / "part2.jsonl"
    recs = _sample_records()

    f1.write_text("\n" + json.dumps(recs[0]) + "\n\n", encoding="utf-8")
    f2.write_text(json.dumps(recs[1]) + "\n", encoding="utf-8")

    loaded_all = mod.load_dump_records([str(f1), str(f2)])
    assert len(loaded_all) == 2
    assert [r["turn"] for r in loaded_all] == [0, 1]

    loaded_cap = mod.load_dump_records([str(f1), str(f2)], max_records=1)
    assert len(loaded_cap) == 1
    assert loaded_cap[0]["turn"] == 0


def test_load_dump_records_missing_and_malformed(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        mod.load_dump_records([str(tmp_path / "missing.jsonl")])

    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text('{"ok": 1}\n{not valid json}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        mod.load_dump_records([str(bad_file)])


# ---------------------------------------------------------------------------
# 3. Ranking evaluation helpers
# ---------------------------------------------------------------------------


def test_normalize_and_evaluate_single_ranking():
    assert mod.normalize_gold_titles([]) == set()
    assert mod.evaluate_single_ranking(["A"], set(), top_k=2) is None

    gold = mod.normalize_gold_titles(["The Movie Y!", "Director Z"])
    m_k2 = mod.evaluate_single_ranking(["Noise", "movie y", "Director Z"], gold, top_k=2)
    assert m_k2 is not None
    assert m_k2["hit"] == 1.0
    assert m_k2["recall"] == pytest.approx(0.5)
    assert m_k2["all_gold"] == 0.0
    assert m_k2["mrr"] == pytest.approx(0.5)

    m_k3 = mod.evaluate_single_ranking(["Noise", "movie y", "Director Z"], gold, top_k=3)
    assert m_k3 is not None
    assert m_k3["recall"] == pytest.approx(1.0)
    assert m_k3["all_gold"] == 1.0
    assert m_k3["mrr"] == pytest.approx(0.5)


def test_evaluate_config_predictions_turn0_only_sets_turn1p_nan():
    recs = [_sample_records()[0]]  # only turn 0
    metrics = mod.evaluate_config_predictions(recs, [["Movie Y", "Noise 1"]], top_k=2)
    assert metrics["num_eval_turns"] == 1
    assert metrics["num_turn0"] == 1
    assert metrics["num_turn1p"] == 0
    assert metrics["turn0_recall_at_k"] == pytest.approx(0.5)
    assert math.isnan(metrics["turn1p_recall_at_k"])
    assert metrics["cum_recall"] == pytest.approx(0.5)
    assert metrics["cum_all_gold"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. build_scoring_grid, precompute_e5_scores & run_ablation
# ---------------------------------------------------------------------------


def test_build_scoring_grid_no_redundant_combinations():
    grid = mod.build_scoring_grid(
        scoring_modes=["e5_only", "linear", "rrf"],
        alphas=[0.2, 0.7],
        rrf_ks=[20, 60],
    )
    assert grid == [
        ("e5_only", None, None),
        ("linear", 0.2, None),
        ("linear", 0.7, None),
        ("rrf", None, 20),
        ("rrf", None, 60),
    ]


def test_run_ablation_empty_records():
    df = mod.run_ablation(records=[], reranker=FakeScoreReranker())
    assert df.empty


def test_run_ablation_baseline_oracle_rerank_skip_turn0_and_cache():
    records = _sample_records()
    reranker = FakeScoreReranker(target_keywords={"movie y": 5.0, "director z": 5.0})

    df = mod.run_ablation(
        records=records,
        reranker=reranker,
        top_k=2,
        bm25_top_k_list=[4],
        scoring_modes=["e5_only", "rrf", "linear"],
        alphas=[0.0, 1.0],
        rrf_ks=[60],
        query_modes=["q1_sym", "q3_desc_only"],
        kirag_formats=[True],
        skip_turn0_options=[False, True],
    )

    # BM25 baseline top-2 gets only Noise docs -> 0.0 recall
    bm25_row = df[df["config_name"] == "bm25_baseline"].iloc[0]
    assert bool(bm25_row["is_reranked"]) is False
    assert bm25_row["recall_at_k"] == pytest.approx(0.0)
    assert bm25_row["cum_all_gold"] == pytest.approx(0.0)

    # Oracle@4 contains both gold docs at turn 0 and Director Z at turn 1
    oracle_row = df[df["config_name"] == "oracle_pool@4"].iloc[0]
    assert bool(oracle_row["is_reranked"]) is False
    assert oracle_row["turn0_recall_at_k"] == pytest.approx(1.0)
    assert oracle_row["cum_all_gold"] == pytest.approx(1.0)

    # e5_only (all turns) promotes gold docs into top-2
    e5_all = df[df["config_name"] == "p4_e5_only_raw_q1_sym_kirag_allT"].iloc[0]
    assert e5_all["turn0_recall_at_k"] == pytest.approx(1.0)
    assert e5_all["turn1p_recall_at_k"] == pytest.approx(0.5)
    assert e5_all["cum_all_gold"] == pytest.approx(1.0)

    # skip_rerank_turn0=True keeps BM25 order on turn 0 (0.0) and reranks turn 1 (0.5)
    e5_skip = df[df["config_name"] == "p4_e5_only_raw_q1_sym_kirag_skipT0"].iloc[0]
    assert e5_skip["turn0_recall_at_k"] == pytest.approx(0.0)
    assert e5_skip["turn1p_recall_at_k"] == pytest.approx(0.5)
    assert e5_skip["cum_all_gold"] == pytest.approx(0.0)

    # linear with alpha=1.0 puts 100% weight on BM25 -> matches baseline (0.0)
    lin_bm25 = df[df["config_name"] == "p4_linear_a1_q1_sym_kirag_allT"].iloc[0]
    assert lin_bm25["recall_at_k"] == pytest.approx(0.0)

    # Precomputation efficiency: 2 records x 2 query_modes x 1 format = 4 calls total
    # across 16 reranked configurations, with cache reuse across query modes and turns
    assert len(reranker.calls) == 4
    assert reranker.cache_hits > 0


def test_precompute_respects_kirag_format_flag():
    records = [_sample_records()[0]]
    reranker = FakeScoreReranker()

    mod.precompute_e5_scores(
        records=records,
        reranker=reranker,
        query_modes=["q1_sym"],
        kirag_formats=[True, False],
        max_pool_k=2,
    )
    assert len(reranker.calls) == 2
    assert reranker.calls[0]["passages"][0].startswith("title:")
    assert not reranker.calls[1]["passages"][0].startswith("title:")


# ---------------------------------------------------------------------------
# 5. main() end-to-end CLI
# ---------------------------------------------------------------------------


def test_main_writes_csv_and_json(monkeypatch, tmp_path: Path):
    dump_file = tmp_path / "dump.jsonl"
    out_csv = tmp_path / "out" / "ablation.csv"
    out_json = tmp_path / "out" / "ablation.json"
    dump_file.write_text(
        "\n".join(json.dumps(r) for r in _sample_records()) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        mod,
        "E5Reranker",
        lambda **kwargs: FakeScoreReranker({"movie y": 5.0, "director z": 5.0}),
    )

    mod.main(
        [
            "--dump_path",
            str(dump_file),
            "--output_csv",
            str(out_csv),
            "--output_json",
            str(out_json),
            "--top_k",
            "2",
            "--bm25_top_k_list",
            "4",
            "--scoring_modes",
            "e5_only",
            "--query_modes",
            "q1_sym",
            "--skip_turn0_options",
            "false",
        ]
    )

    assert out_csv.exists()
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["num_records"] == 2
    assert len(payload["results"]) == 3  # bm25_baseline + oracle_pool@4 + 1 reranked config