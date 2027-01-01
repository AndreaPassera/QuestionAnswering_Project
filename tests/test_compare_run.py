# -*- coding: utf-8 -*-
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import extensions.hybrid_retrieval.compare_run as mod


def _make_pred_df(answers, correct_flags, ret_flags, ret_titles, turns, ids=None):
    rows = []
    if ids is None:
        ids = [f"q{i}" for i in range(1, len(answers) + 1)]

    for qid, ans, corr, rflag, rtit, trn in zip(
        ids, answers, correct_flags, ret_flags, ret_titles, turns
    ):
        # Add an intermediate turn when trn > 1 to verify final-turn collapse
        if trn > 1:
            rows.append(
                {
                    "ID": qid,
                    "Turn": 1,
                    "Reasoner Answer": "",
                    "Gold Answer": "['Paris']",
                    "Correct Answer": False,
                    "Gold Retrieved Docs": "['Doc A', 'Doc B']",
                    "Retrieved Titles So Far": "['Doc A']",
                    "Correct Retrieval": False,
                }
            )
        rows.append(
            {
                "ID": qid,
                "Turn": trn,
                "Reasoner Answer": ans,
                "Gold Answer": "['Paris']",
                "Correct Answer": corr,
                "Gold Retrieved Docs": "['Doc A', 'Doc B']",
                "Retrieved Titles So Far": str(rtit),
                "Correct Retrieval": rflag,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Passo 1: parse_args & parse_runtime_log
# ---------------------------------------------------------------------------


def test_parse_args_defaults_and_validation():
    args = mod.parse_args(
        ["--baseline_csv", "base.csv", "--hybrid_csv", "hyb.csv"]
    )
    assert args.baseline_csv == "base.csv"
    assert args.hybrid_csv == "hyb.csv"
    assert args.baseline_name == "baseline"
    assert args.hybrid_name == "hybrid"
    assert args.baseline_log is None
    assert args.hybrid_log is None
    assert args.n_bootstrap == 2000
    assert args.seed == 42
    assert args.output_csv is None
    assert args.output_json is None

    with pytest.raises(ValueError):
        mod.parse_args(
            [
                "--baseline_csv",
                "base.csv",
                "--hybrid_csv",
                "hyb.csv",
                "--n_bootstrap",
                "0",
            ]
        )


def test_parse_runtime_log_reads_last_block(tmp_path: Path):
    log_file = tmp_path / "run.log"
    log_file.write_text(
        """
===== Final Evaluation =====
Total Time (s): 10.00
BM25 Time (s): 0.50
===== Final Evaluation =====
Total Time (s): 42.50
BM25 Time (s): 1.25
E5 Rerank Time (s): 3.75
CUDA Peak Memory (MB) - Allocated: 6120.5 | Reserved: 6800.0
============================================
""",
        encoding="utf-8",
    )
    stats = mod.parse_runtime_log(str(log_file))
    assert stats["total_time_s"] == pytest.approx(42.5)
    assert stats["bm25_time_s"] == pytest.approx(1.25)
    assert stats["e5_rerank_time_s"] == pytest.approx(3.75)
    assert stats["cuda_peak_alloc_mb"] == pytest.approx(6120.5)
    assert stats["cuda_peak_reserved_mb"] == pytest.approx(6800.0)


def test_parse_runtime_log_missing_or_baseline_only(tmp_path: Path):
    assert mod.parse_runtime_log(None) == {}
    assert mod.parse_runtime_log(str(tmp_path / "nonexistent.log")) == {}

    plain_log = tmp_path / "bm25_only.log"
    plain_log.write_text(
        "\n===== Final Evaluation =====\nAverage Turn: 2.10\n",
        encoding="utf-8",
    )
    assert mod.parse_runtime_log(str(plain_log)) == {}


# ---------------------------------------------------------------------------
# Passo 2: extract_per_question_metrics, paired_bootstrap & compare_prediction_dfs
# ---------------------------------------------------------------------------


def test_extract_per_question_metrics_collapses_turns_and_normalizes():
    df = _make_pred_df(
        answers=["Paris", "London"],
        correct_flags=[True, False],
        ret_flags=[True, False],
        ret_titles=[["The Doc A!", "doc b"], ["Doc A"]],
        turns=[2, 3],
    )
    out = mod.extract_per_question_metrics(df)
    assert list(out["ID"]) == ["q1", "q2"]
    assert list(out["em"]) == [1.0, 0.0]
    assert out.loc[0, "f1"] == pytest.approx(1.0)
    assert out.loc[1, "f1"] == pytest.approx(0.0)
    assert out.loc[0, "retrieval_recall"] == pytest.approx(1.0)
    assert out.loc[1, "retrieval_recall"] == pytest.approx(0.5)
    assert list(out["turns"]) == [2.0, 3.0]


def test_paired_bootstrap_summary_empty_and_identical():
    empty = mod.paired_bootstrap_summary(np.array([]), np.array([]), n_bootstrap=100)
    assert empty["n"] == 0
    assert math.isnan(empty["delta"])

    same = mod.paired_bootstrap_summary(
        np.array([1.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0]), n_bootstrap=200, seed=7
    )
    assert same["delta"] == pytest.approx(0.0)
    assert same["ci_low"] == pytest.approx(0.0)
    assert same["ci_high"] == pytest.approx(0.0)
    assert same["p_value"] == pytest.approx(1.0)


def test_compare_prediction_dfs_alignment_and_deltas():
    base_df = _make_pred_df(
        answers=["London", "Paris", "Rome", "Berlin", "Madrid"],
        correct_flags=[False, True, False, False, False],
        ret_flags=[False, True, False, False, False],
        ret_titles=[["Doc A"], ["Doc A", "Doc B"], [], ["Doc A"], []],
        turns=[3, 2, 3, 2, 3],
        ids=["q1", "q2", "q3", "q4", "q_only_base"],
    )
    hyb_df = _make_pred_df(
        answers=["Paris", "Paris", "Paris", "Berlin"],
        correct_flags=[True, True, True, False],
        ret_flags=[True, True, True, False],
        ret_titles=[["Doc A", "Doc B"], ["Doc A", "Doc B"], ["Doc A", "Doc B"], ["Doc A"]],
        turns=[2, 1, 2, 2],
        ids=["q1", "q2", "q3", "q4"],
    )

    summary_df, meta = mod.compare_prediction_dfs(
        base_df, hyb_df, n_bootstrap=500, seed=123
    )
    assert meta == {
        "baseline_questions": 5,
        "hybrid_questions": 4,
        "aligned_questions": 4,
    }

    em_row = summary_df[summary_df["metric"] == "em"].iloc[0]
    assert em_row["baseline_mean"] == pytest.approx(0.25)
    assert em_row["hybrid_mean"] == pytest.approx(0.75)
    assert em_row["delta"] == pytest.approx(0.50)
    assert em_row["ci_low"] >= 0.0

    turns_row = summary_df[summary_df["metric"] == "turns"].iloc[0]
    assert turns_row["delta"] == pytest.approx(-0.75)


# ---------------------------------------------------------------------------
# Passo 3: main() CLI end-to-end
# ---------------------------------------------------------------------------


def test_main_cli_exports_csv_and_json(tmp_path: Path):
    base_csv = tmp_path / "base.csv"
    hyb_csv = tmp_path / "hyb.csv"
    hyb_log = tmp_path / "hyb.log"
    out_csv = tmp_path / "out" / "cmp.csv"
    out_json = tmp_path / "out" / "cmp.json"

    _make_pred_df(
        ["London", "Paris"],
        [False, True],
        [False, True],
        [["Doc A"], ["Doc A", "Doc B"]],
        [2, 1],
    ).to_csv(base_csv, index=False)

    _make_pred_df(
        ["Paris", "Paris"],
        [True, True],
        [True, True],
        [["Doc A", "Doc B"], ["Doc A", "Doc B"]],
        [1, 1],
    ).to_csv(hyb_csv, index=False)

    hyb_log.write_text(
        "\n===== Final Evaluation =====\nTotal Time (s): 15.0\n",
        encoding="utf-8",
    )

    mod.main(
        [
            "--baseline_csv",
            str(base_csv),
            "--hybrid_csv",
            str(hyb_csv),
            "--baseline_name",
            "bm25",
            "--hybrid_name",
            "bm25_e5",
            "--hybrid_log",
            str(hyb_log),
            "--n_bootstrap",
            "200",
            "--output_csv",
            str(out_csv),
            "--output_json",
            str(out_json),
        ]
    )

    assert out_csv.exists()
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["baseline_name"] == "bm25"
    assert payload["hybrid_name"] == "bm25_e5"
    assert payload["alignment"]["aligned_questions"] == 2
    assert len(payload["metrics"]) == 5
    assert payload["runtime"]["bm25_e5"]["total_time_s"] == pytest.approx(15.0)