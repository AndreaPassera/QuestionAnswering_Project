# -*- coding: utf-8 -*-
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import inference.inference_bm25_e5_hybrid as mod
from extensions.hybrid_retrieval.query_variants import VALID_QUERY_MODES
from extensions.hybrid_retrieval.scoring import VALID_SCORING_MODES


# ---------------------------------------------------------------------------
# Lightweight test doubles (no Pyserini / JVM, no HF models, no GPU)
# ---------------------------------------------------------------------------


class FakeHit:
    def __init__(self, docid: str, score: float):
        self.docid = docid
        self.score = score


class FakeSearcher:
    def __init__(
        self,
        hits_by_query: dict[str, list[FakeHit]] | None = None,
        default_hits: list[FakeHit] | None = None,
    ):
        self.hits_by_query = hits_by_query or {}
        self.default_hits = default_hits or []
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, k: int = 10) -> list[FakeHit]:
        self.calls.append((query, k))
        hits = self.hits_by_query.get(query, self.default_hits)
        return hits[:k]


class FakeReranker:
    def __init__(self, reverse: bool = True):
        self.reverse = reverse
        self.calls: list[dict[str, Any]] = []

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 6,
        scoring_mode: str = "e5_only",
        alpha: float = 0.5,
        rrf_k: int = 60,
        use_kirag_format: bool = True,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            {
                "query": query,
                "candidate_ids": [c["doc_id"] for c in candidates],
                "top_k": top_k,
                "scoring_mode": scoring_mode,
                "alpha": alpha,
                "rrf_k": rrf_k,
                "use_kirag_format": use_kirag_format,
            }
        )
        ordered = list(reversed(candidates)) if self.reverse else list(candidates)
        return ordered[:top_k]

    def get_cache_stats(self) -> dict[str, int]:
        return {"hits": len(self.calls), "misses": 1, "size": 4}


def _make_corpus(n: int = 6) -> dict[str, dict[str, str]]:
    return {
        f"d{i}": {
            "title": f"Title {i}",
            "text": f"Sentence one of doc {i}. Sentence two of doc {i}.",
        }
        for i in range(1, n + 1)
    }


# ---------------------------------------------------------------------------
# 1. parse_args
# ---------------------------------------------------------------------------


def test_parse_args_defaults():
    args = mod.parse_args(["--experiment_name", "hotpotqa_smoke"])
    assert args.experiment_name == "hotpotqa_smoke"
    assert args.top_docs == 6
    assert args.bm25_top_k == 50
    assert args.use_e5_rerank is False
    assert args.scoring_mode == "e5_only"
    assert args.alpha == 0.5
    assert args.rrf_k == 60
    assert args.e5_query_mode == "q1_sym"
    assert args.no_4bit is False
    assert args.resume is False
    assert args.no_e5_fp16 is False
    assert args.no_e5_cache is False
    assert args.no_kirag_format is False
    assert args.skip_rerank_turn0 is False
    assert args.dump_candidates_path is None


def test_parse_args_custom_flags():
    scoring_mode = list(VALID_SCORING_MODES)[-1]
    query_mode = list(VALID_QUERY_MODES)[-1]
    args = mod.parse_args(
        [
            "--experiment_name",
            "exp_hybrid",
            "--dataset_name",
            "hotpotqa",
            "--top_docs",
            "4",
            "--bm25_top_k",
            "30",
            "--use_e5_rerank",
            "--scoring_mode",
            scoring_mode,
            "--alpha",
            "0.75",
            "--rrf_k",
            "40",
            "--e5_query_mode",
            query_mode,
            "--no_4bit",
            "--resume",
            "--no_e5_fp16",
            "--no_e5_cache",
            "--no_kirag_format",
            "--skip_rerank_turn0",
            "--remove_repeat_docs",
            "--dump_candidates_path",
            "dumps/cand.jsonl",
        ]
    )
    assert args.dataset_name == "hotpotqa"
    assert args.top_docs == 4
    assert args.bm25_top_k == 30
    assert args.use_e5_rerank is True
    assert args.scoring_mode == scoring_mode
    assert args.alpha == 0.75
    assert args.rrf_k == 40
    assert args.e5_query_mode == query_mode
    assert args.no_4bit is True
    assert args.resume is True
    assert args.no_e5_fp16 is True
    assert args.no_e5_cache is True
    assert args.no_kirag_format is True
    assert args.skip_rerank_turn0 is True
    assert args.remove_repeat_docs is True
    assert args.dump_candidates_path == "dumps/cand.jsonl"


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--experiment_name", "e", "--top_docs", "0"],
        ["--experiment_name", "e", "--bm25_top_k", "-5"],
        ["--experiment_name", "e", "--alpha", "-0.1"],
        ["--experiment_name", "e", "--alpha", "1.1"],
        ["--experiment_name", "e", "--rrf_k", "0"],
    ],
)
def test_parse_args_validation_errors(bad_args):
    with pytest.raises(ValueError):
        mod.parse_args(bad_args)


# ---------------------------------------------------------------------------
# 2. append_candidate_dump_jsonl
# ---------------------------------------------------------------------------


def test_append_candidate_dump_jsonl_creates_dirs_and_appends(tmp_path: Path):
    dump_file = tmp_path / "nested" / "dir" / "candidates.jsonl"

    mod.append_candidate_dump_jsonl(str(dump_file), [{"id": 1, "path": Path("a/b")}])
    mod.append_candidate_dump_jsonl(str(dump_file), [{"id": 2, "turn": 1}])

    lines = dump_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    rec2 = json.loads(lines[1])
    assert rec1["id"] == 1
    assert rec1["path"] == "a/b"
    assert rec2 == {"id": 2, "turn": 1}


def test_append_candidate_dump_jsonl_noop_on_empty(tmp_path: Path):
    dump_file = tmp_path / "should_not_exist.jsonl"
    mod.append_candidate_dump_jsonl(str(dump_file), [])
    mod.append_candidate_dump_jsonl("", [{"id": 1}])
    assert not dump_file.exists()


# ---------------------------------------------------------------------------
# 3. hybrid_search_batch
# ---------------------------------------------------------------------------


def test_hybrid_search_batch_raises_without_searcher_or_corpus(monkeypatch):
    monkeypatch.setattr(mod, "searcher", None)
    monkeypatch.setattr(mod, "corpus", None)
    with pytest.raises(RuntimeError):
        mod.hybrid_search_batch(
            bm25_queries=["q"],
            questions=["q?"],
            missing_facts_batch=[[]],
            all_past_doc_ids=[[]],
        )


def test_hybrid_search_batch_filters_corpus_past_and_duplicates():
    corpus = _make_corpus(5)
    hits = [
        FakeHit("missing_in_corpus", 10.0),
        FakeHit("d1", 9.0),  # already seen in past_doc_ids
        FakeHit("d2", 8.0),
        FakeHit("d2", 7.5),  # duplicate within same turn
        FakeHit("d3", 7.0),
        FakeHit("d4", 6.0),
    ]
    searcher = FakeSearcher(default_hits=hits)
    reranker = FakeReranker()

    titles, texts, doc_ids, timing = mod.hybrid_search_batch(
        bm25_queries=["  test query  "],
        questions=["What is test?"],
        missing_facts_batch=[[]],
        all_past_doc_ids=[["d1"]],
        k=2,
        bm25_top_k=50,
        remove_repeat_docs=True,
        use_e5_rerank=False,
        reranker=reranker,
        searcher_obj=searcher,
        corpus_obj=corpus,
    )

    assert doc_ids == [["d2", "d3"]]
    assert titles == [["Title 2", "Title 3"]]
    assert texts == [[corpus["d2"]["text"], corpus["d3"]["text"]]]
    assert searcher.calls == [("test query", 51)]  # max(2, 50) + len({"d1"})
    assert reranker.calls == []
    assert timing["bm25_time"] >= 0.0
    assert timing["e5_rerank_time"] == 0.0


def test_hybrid_search_batch_allows_repeats_when_flag_false():
    corpus = _make_corpus(3)
    searcher = FakeSearcher(default_hits=[FakeHit("d1", 5.0), FakeHit("d2", 4.0)])

    _, _, doc_ids, _ = mod.hybrid_search_batch(
        bm25_queries=["q"],
        questions=["q?"],
        missing_facts_batch=[[]],
        all_past_doc_ids=[["d1"]],
        k=2,
        remove_repeat_docs=False,
        use_e5_rerank=False,
        searcher_obj=searcher,
        corpus_obj=corpus,
    )
    assert doc_ids == [["d1", "d2"]]
    assert searcher.calls == [("q", 50)]  # past_set is empty when remove_repeat_docs=False


def test_hybrid_search_batch_empty_results_fallback():
    corpus = _make_corpus(2)
    searcher = FakeSearcher(default_hits=[FakeHit("unknown_doc", 1.0)])

    titles, texts, doc_ids, _ = mod.hybrid_search_batch(
        bm25_queries=["q"],
        questions=["q?"],
        missing_facts_batch=[[]],
        all_past_doc_ids=[[]],
        k=2,
        searcher_obj=searcher,
        corpus_obj=corpus,
    )
    assert titles == [["No results found."]]
    assert texts == [["No results found."]]
    assert doc_ids == [[""]]


def test_hybrid_search_batch_isolates_questions_within_batch():
    corpus = _make_corpus(3)
    hits = [FakeHit("d1", 9.0), FakeHit("d2", 8.0), FakeHit("d3", 7.0)]
    searcher = FakeSearcher(default_hits=hits)

    _, _, doc_ids, _ = mod.hybrid_search_batch(
        bm25_queries=["q1", "q2"],
        questions=["Question 1?", "Question 2?"],
        missing_facts_batch=[[], []],
        all_past_doc_ids=[[], []],
        k=2,
        searcher_obj=searcher,
        corpus_obj=corpus,
    )
    # Both questions must independently receive d1 and d2 (seen_in_turn must not leak across batch items)
    assert doc_ids == [["d1", "d2"], ["d1", "d2"]]


def test_hybrid_search_batch_rerank_and_skip_turn0():
    corpus = _make_corpus(5)
    hits = [FakeHit(f"d{i}", 10.0 - i) for i in range(1, 6)]
    searcher = FakeSearcher(default_hits=hits)
    reranker = FakeReranker(reverse=True)

    # Turn 0 with skip_rerank_turn0=True -> must skip E5 and keep BM25 order
    _, _, doc_ids_t0, timing_t0 = mod.hybrid_search_batch(
        bm25_queries=["q"],
        questions=["Who founded X?"],
        missing_facts_batch=[[]],
        all_past_doc_ids=[[]],
        turn=0,
        k=2,
        bm25_top_k=4,
        use_e5_rerank=True,
        skip_rerank_turn0=True,
        reranker=reranker,
        searcher_obj=searcher,
        corpus_obj=corpus,
    )
    assert doc_ids_t0 == [["d1", "d2"]]
    assert len(reranker.calls) == 0
    assert timing_t0["e5_rerank_time"] == 0.0

    # Turn 1 with skip_rerank_turn0=True -> must fetch bm25_top_k=4 and rerank
    _, _, doc_ids_t1, _ = mod.hybrid_search_batch(
        bm25_queries=["q"],
        questions=["Who founded X?"],
        missing_facts_batch=[[{"target": "X", "slot": "founder", "description": "founder of X"}]],
        all_past_doc_ids=[[]],
        turn=1,
        k=2,
        bm25_top_k=4,
        use_e5_rerank=True,
        skip_rerank_turn0=True,
        scoring_mode="e5_only",
        alpha=0.6,
        rrf_k=30,
        use_kirag_format=False,
        reranker=reranker,
        searcher_obj=searcher,
        corpus_obj=corpus,
    )
    assert doc_ids_t1 == [["d4", "d3"]]  # reversed top-4 sliced to k=2
    assert len(reranker.calls) == 1
    assert reranker.calls[0]["candidate_ids"] == ["d1", "d2", "d3", "d4"]
    assert reranker.calls[0]["top_k"] == 2
    assert reranker.calls[0]["alpha"] == 0.6
    assert reranker.calls[0]["rrf_k"] == 30
    assert reranker.calls[0]["use_kirag_format"] is False


def test_hybrid_search_batch_dump_full_pool_even_in_baseline(tmp_path: Path):
    corpus = _make_corpus(5)
    hits = [FakeHit(f"d{i}", 10.0 - i) for i in range(1, 6)]
    searcher = FakeSearcher(default_hits=hits)
    dump_file = tmp_path / "baseline_pool.jsonl"
    past_ids = ["d1"]

    _, _, doc_ids, _ = mod.hybrid_search_batch(
        bm25_queries=["query text"],
        questions=["Original Q?"],
        missing_facts_batch=[[]],
        all_past_doc_ids=[past_ids],
        turn=0,
        dataset_name="hotpotqa",
        k=2,
        bm25_top_k=4,
        remove_repeat_docs=True,
        use_e5_rerank=False,
        dump_candidates_path=str(dump_file),
        ids=["q_001"],
        gold_docs_batch=[["Title 4"]],
        searcher_obj=searcher,
        corpus_obj=corpus,
    )

    # Mutate original list afterwards to verify snapshot copy
    past_ids.append("d2")

    assert doc_ids == [["d2", "d3"]]  # output sliced to k=2
    records = [json.loads(line) for line in dump_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    rec = records[0]
    assert rec["id"] == "q_001"
    assert rec["turn"] == 0
    assert rec["dataset_name"] == "hotpotqa"
    assert rec["question"] == "Original Q?"
    assert rec["gold_docs"] == ["Title 4"]
    assert rec["bm25_query"] == "query text"
    assert rec["e5_query"] is None
    assert rec["past_doc_ids"] == ["d1"]
    # Pool must contain all bm25_top_k=4 fresh candidates (d2..d5), not just k=2
    assert [c["doc_id"] for c in rec["candidates"]] == ["d2", "d3", "d4", "d5"]


def test_hybrid_search_batch_ignores_whitespace_dump_path(tmp_path: Path):
    corpus = _make_corpus(2)
    searcher = FakeSearcher(default_hits=[FakeHit("d1", 1.0)])

    _, _, doc_ids, _ = mod.hybrid_search_batch(
        bm25_queries=["q"],
        questions=["q?"],
        missing_facts_batch=[[]],
        all_past_doc_ids=[[]],
        k=1,
        dump_candidates_path="   ",
        searcher_obj=searcher,
        corpus_obj=corpus,
    )
    assert doc_ids == [["d1"]]
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# 4. main_batch (multi-turn alignment, timing, dump snapshot, skip_turn0)
# ---------------------------------------------------------------------------


def test_main_batch_multiturn_alignment_and_hybrid_flow(monkeypatch, tmp_path: Path):
    corpus = _make_corpus(6)
    hits = [FakeHit(f"d{i}", 10.0 - i) for i in range(1, 7)]
    searcher = FakeSearcher(default_hits=hits)
    reranker = FakeReranker(reverse=True)

    monkeypatch.setattr(mod, "corpus", corpus)
    monkeypatch.setattr(mod, "searcher", searcher)
    monkeypatch.setattr(mod, "e5_reranker", reranker)

    gate_call_idx = {"n": 0}

    def fake_gate(questions, contexts, gate_model_obj, gate_tokenizer_obj, max_new_tokens=256):
        n = gate_call_idx["n"]
        gate_call_idx["n"] += 1
        if n == 0:
            # Turn 0: Q1 overconfident on empty evidence -> must be forced to retrieve; Q2 needs retrieval
            assert len(questions) == 2
            return [True, False], [
                [],
                [{"category": "entity", "target": "E2", "slot": "city", "description": "city of E2"}],
            ]
        if n == 1:
            # Turn 1: Q1 now sufficient (finishes), Q2 still needs retrieval
            assert len(questions) == 2
            return [True, False], [
                [],
                [{"category": "entity", "target": "E2", "slot": "year", "description": "year of E2"}],
            ]
        # Turn 2: only Q2 remains
        assert questions == ["Q2?"]
        return [False], [[]]

    def fake_selector(
        questions,
        titles_batch,
        texts_batch,
        missing_facts_batch=None,
        dataset_name=None,
        gpt=False,
        return_top_k=6,
        max_sents_per_doc=40,
    ):
        return [[[1] for _ in titles] for titles in titles_batch]

    def fake_reasoner(system_prefixes, task_contents, **kwargs):
        return ["Paris" for _ in task_contents]

    monkeypatch.setattr(mod, "call_suff_gate_batch", fake_gate)
    monkeypatch.setattr(mod, "concat_and_pick_sentences_batch", fake_selector)
    monkeypatch.setattr(mod, "call_reasoner_batch", fake_reasoner)
    monkeypatch.setattr(mod, "extract_final_answer_and_rationale", lambda text, qtype: (text, ""))

    dump_file = tmp_path / "multiturn_dump.jsonl"
    timing_acc = {"bm25_time": 0.0, "e5_rerank_time": 0.0}

    results = mod.main_batch(
        task_contents=["Question: Q1?\nContext:\n", "Question: Q2?\nContext:\n"],
        question_type="OEQ",
        ids=["id1", "id2"],
        batch_gold_answers=[["Paris"], ["Paris"]],
        gold_retrieved_docs=[["Title 1"], ["Title 6"]],
        checkpoint_file=None,
        max_turns=2,
        dataset_name="hotpotqa",
        gpt=False,
        top_docs=2,
        remove_repeat_docs=True,
        batch_questions=["Q1?", "Q2?"],
        write_csv=False,
        bm25_top_k=4,
        use_e5_rerank=True,
        skip_rerank_turn0=True,
        dump_candidates_path=str(dump_file),
        reranker=reranker,
        timing_accumulator=timing_acc,
    )

    # 2 rows at Turn 1, 2 rows at Turn 2 (Q1 finishes, Q2 continues), 1 row at Turn 3 (Q2 hits max_turns)
    assert len(results) == 5
    assert timing_acc["bm25_time"] >= 0.0
    assert timing_acc["e5_rerank_time"] >= 0.0

    # Reranker skipped on turn 0 (2 questions), invoked once on turn 1 (only Q2)
    assert len(reranker.calls) == 1
    assert reranker.calls[0]["candidate_ids"] == ["d3", "d4", "d5", "d6"]

    # Check dumped JSONL records alignment
    dumped = [json.loads(line) for line in dump_file.read_text(encoding="utf-8").splitlines()]
    assert len(dumped) == 3  # turn 0: id1, id2; turn 1: id2
    t0_records = [r for r in dumped if r["turn"] == 0]
    t1_records = [r for r in dumped if r["turn"] == 1]
    assert [r["id"] for r in t0_records] == ["id1", "id2"]
    assert len(t1_records) == 1
    assert t1_records[0]["id"] == "id2"
    assert t1_records[0]["question"] == "Q2?"
    assert t1_records[0]["gold_docs"] == ["Title 6"]
    assert t1_records[0]["past_doc_ids"] == ["d1", "d2"]
    assert t1_records[0]["e5_query"] is not None

    # Q2 on turn 1 got d6 and d5 (reversed from d3..d6) -> Title 6 retrieved -> Correct Retrieval True
    q2_final = [r for r in results if r["ID"] == "id2"][-1]
    assert q2_final["Correct Retrieval"] is True
    assert q2_final["Correct Answer"] is True


# ---------------------------------------------------------------------------
# 5. run_system (logging, timing/cache stats, --resume, empty slice)
# ---------------------------------------------------------------------------


def test_run_system_logs_metrics_and_supports_resume(monkeypatch, tmp_path: Path):
    input_csv = tmp_path / "input.csv"
    output_csv = tmp_path / "out" / "preds.csv"
    log_file = tmp_path / "logs" / "run.log"

    pd.DataFrame(
        [
            {"ID": 101, "Question": "Q1?", "Answer": "['A1']", "Documents": "['T1']"},
            {"ID": 102, "Question": "Q2?", "Answer": "['A2']", "Documents": "['T2']"},
            {"ID": 103, "Question": "Q3?", "Answer": "['A3']", "Documents": "['T3']"},
        ]
    ).to_csv(input_csv, index=False)

    seen_batches: list[list[Any]] = []

    def fake_main_batch(**kwargs):
        ids = kwargs["ids"]
        seen_batches.append(list(ids))
        acc = kwargs["timing_accumulator"]
        if acc is not None:
            acc["bm25_time"] += 0.25
            acc["e5_rerank_time"] += 0.50
        return [
            {
                "ID": qid,
                "Turn": 1,
                "Reasoner Task Content": "",
                "Evidence Context So Far": "",
                "Raw Retrieved Docs": "",
                "Gate Output": True,
                "SuffMissingFacts": [],
                "Reasoner Answer": "a",
                "Gold Answer": ["a"],
                "Correct Answer": True,
                "Gold Retrieved Docs": ["T"],
                "Retrieved Titles So Far": ["T"],
                "Correct Retrieval": True,
            }
            for qid in ids
        ]

    monkeypatch.setattr(mod, "main_batch", fake_main_batch)
    reranker = FakeReranker()

    # Run 1: process first 2 questions
    mod.run_system(
        input_file=str(input_csv),
        output_file=str(output_csv),
        question_type="OEQ",
        log_file=str(log_file),
        dataset_name="hotpotqa",
        batch_size=2,
        start_index=0,
        end_index=2,
        use_e5_rerank=True,
        reranker=reranker,
    )
    assert seen_batches == [[101, 102]]
    log_text = log_file.read_text(encoding="utf-8")
    assert "Use E5 Rerank: True" in log_text
    assert "BM25 Time (s): 0.25" in log_text
    assert "E5 Rerank Time (s): 0.50" in log_text
    assert "E5 Cache Stats:" in log_text

    # Run 2: resume over all 3 questions -> must skip 101 and 102, run only 103
    mod.run_system(
        input_file=str(input_csv),
        output_file=str(output_csv),
        question_type="OEQ",
        log_file=str(log_file),
        dataset_name="hotpotqa",
        batch_size=2,
        start_index=0,
        end_index=3,
        resume=True,
        use_e5_rerank=True,
        reranker=reranker,
    )
    assert seen_batches == [[101, 102], [103]]
    out_df = pd.read_csv(output_csv)
    assert sorted(out_df["ID"].tolist()) == [101, 102, 103]


def test_run_system_empty_slice_returns_cleanly(tmp_path: Path):
    input_csv = tmp_path / "input.csv"
    output_csv = tmp_path / "preds.csv"
    log_file = tmp_path / "run.log"
    pd.DataFrame([{"ID": 1, "Question": "Q?", "Answer": "['A']", "Documents": "['T']"}]).to_csv(
        input_csv, index=False
    )

    mod.run_system(
        input_file=str(input_csv),
        output_file=str(output_csv),
        question_type="OEQ",
        log_file=str(log_file),
        dataset_name="hotpotqa",
        start_index=5,
        end_index=2,
    )
    assert not output_csv.exists()
    assert not log_file.exists()