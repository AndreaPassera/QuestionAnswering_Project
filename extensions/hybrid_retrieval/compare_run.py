import argparse
import json
import os
import re
import sys
from typing import Any, Optional
import numpy as np
import pandas as pd


sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from utils.evaluation import(
    compute_f1_multiple,
    ensure_list,
    normalize_answer,
)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """
    Parse and validate CLI arguments for comparing baseline and hybrid runs.
    Returns:
    - argparse.Namespace with prediction CSV/log paths, bootstrap settings, and export paths
    Raises ValueError if n_bootstrap is not strictly positive.
    """
    parser = argparse.ArgumentParser(
            description=(
                "Compare baseline and hybrid S2G-RAG end-to-end prediction CSVs "
                "on aligned question IDs using paired bootstrap confidence intervals, "
                "with optional runtime and CUDA memory stats from log files."
            )
        )

    # --- Input CSVs & run labels ---
    parser.add_argument(
        "--baseline_csv",
        type=str,
        required=True,
        help="Path to the baseline predictions CSV file.",
    )
    parser.add_argument(
        "--hybrid_csv",
        type=str,
        required=True,
        help="Path to the hybrid predictions CSV file.",
    )
    parser.add_argument(
        "--baseline_name",
        type=str,
        default="baseline",
        help="Display label for the baseline run.",
    )
    parser.add_argument(
        "--hybrid_name",
        type=str,
        default="hybrid",
        help="Display label for the hybrid run.",
    )

    # --- Optional runtime/VRAM logs ---
    parser.add_argument(
        "--baseline_log",
        type=str,
        default=None,
        help="Optional path to the baseline run log file.",
    )
    parser.add_argument(
        "--hybrid_log",
        type=str,
        default=None,
        help="Optional path to the hybrid run log file.",
    )

    # --- Paired bootstrap settings ---
    parser.add_argument(
        "--n_bootstrap",
        type=int,
        default=2000,
        help="Number of paired bootstrap resamples for CIs and p-values.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible bootstrap sampling.",
    )

    # --- Optional exports ---
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Optional path to save the comparison summary CSV.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional path to save the full comparison summary JSON.",
    )
    

    args = parser.parse_args(argv)

    if args.n_bootstrap <= 0: 
        raise ValueError (
            f"Expected --n_bootstrap value > 0, got {args.n_bootstrap}."
        )

    return args


def parse_runtime_log(log_path: Optional[str]) -> dict[str, float]:
    """
    Extract runtime and peak CUDA memory metrics from the last evaluation block of a log file.
    Returns:
    - dict mapping metric names to float values, or an empty dict if the file is missing/empty
    """
    if not log_path or not os.path.isfile(log_path):
        return {}

    with open(log_path, "r", encoding="utf-8") as f:
        text = f.read()

    blocks = text.split("===== Final Evaluation =====")
    last_block = blocks[-1] if len(blocks) > 1 else text

    patterns = {
        "total_time_s": r"Total Time \(s\):\s*([0-9.]+)",
        "bm25_time_s": r"BM25 Time \(s\):\s*([0-9.]+)",
        "e5_rerank_time_s": r"E5 Rerank Time \(s\):\s*([0-9.]+)",
        "cuda_peak_alloc_mb": r"CUDA Peak Memory \(MB\) - Allocated:\s*([0-9.]+)",
        "cuda_peak_reserved_mb": r"Reserved:\s*([0-9.]+)",
    }

    parsed: dict[str, float] = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, last_block)
        if match:
            parsed[key] = float(match.group(1))

    return parsed


def _to_bool_float(value: Any) -> float:
    """
    Normalize a CSV boolean-like cell value into 1.0 or 0.0.
    Returns:
    - 1.0 for truthy flags (True, non-zero numbers, 'true'/'1'/'yes'), else 0.0
    """
    if value is None:
        return 0.0
    if isinstance(value, (bool, np.bool_)):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float, np.number)):
        return 0.0 if pd.isna(value) else (1.0 if value != 0 else 0.0)
    if isinstance(value, str):
        return 1.0 if value.strip().lower() in ("true", "1", "yes") else 0.0
    return 0.0


def extract_per_question_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse a multi-turn predictions DataFrame to final-turn rows and compute per-question metrics.
    Returns:
    - pandas.DataFrame with columns ("ID", "em", "f1", "correct_retrieval", "retrieval_recall", "turns")
    """
    output_cols = [
        "ID",
        "em",
        "f1",
        "correct_retrieval",
        "retrieval_recall",
        "turns",
    ]
    if df.empty:
        return pd.DataFrame(columns=output_cols)

    work = df.reset_index(drop=True).copy()
    work["ID"] = work["ID"].astype(str)
    work["_turn_num"] = pd.to_numeric(work["Turn"], errors="coerce").fillna(0.0)

    final_idx = work.groupby("ID", sort=False)["_turn_num"].idxmax()
    final_df = work.loc[final_idx]

    rows: list[dict[str, Any]] = []
    for _, row in final_df.iterrows():
        pred_raw = row.get("Reasoner Answer")
        if pred_raw is None or (isinstance(pred_raw, (float, np.floating)) and pd.isna(pred_raw)):
            pred_ans = ""
        else:
            pred_ans = str(pred_raw)

        gold_answers = ensure_list(row.get("Gold Answer"))
        f1_score = (
            float(compute_f1_multiple(pred_ans, gold_answers))
            if gold_answers
            else 0.0
        )

        gold_docs = ensure_list(row.get("Gold Retrieved Docs"))
        ret_docs = ensure_list(row.get("Retrieved Titles So Far"))
        gold_norm = {norm for t in gold_docs if (norm := normalize_answer(t))}
        ret_norm = {norm for t in ret_docs if (norm := normalize_answer(t))}
        retrieval_recall = (
            len(gold_norm.intersection(ret_norm)) / len(gold_norm)
            if gold_norm
            else float("nan")
        )

        rows.append(
            {
                "ID": str(row["ID"]),
                "em": _to_bool_float(row.get("Correct Answer")),
                "f1": f1_score,
                "correct_retrieval": _to_bool_float(row.get("Correct Retrieval")),
                "retrieval_recall": retrieval_recall,
                "turns": float(row["_turn_num"]),
            }
        )

    return pd.DataFrame(rows, columns=output_cols)


def paired_bootstrap_summary(
    base_vals: Any,
    hyb_vals: Any,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compute paired bootstrap mean delta, 95% confidence interval, and two-sided p-value.
    Returns:
    - dict with keys ("n", "baseline_mean", "hybrid_mean", "delta", "ci_low", "ci_high", "p_value")
    Raises ValueError if base_vals and hyb_vals have different lengths.
    """
    base = np.asarray(base_vals, dtype=float)
    hyb = np.asarray(hyb_vals, dtype=float)
    if base.shape != hyb.shape:
        raise ValueError(
            f"Expected aligned arrays of equal shape, got {base.shape} and {hyb.shape}."
        )

    valid = np.isfinite(base) & np.isfinite(hyb)
    n = int(valid.sum())
    if n == 0:
        return {
            "n": 0,
            "baseline_mean": float("nan"),
            "hybrid_mean": float("nan"),
            "delta": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
        }

    base_v = base[valid]
    hyb_v = hyb[valid]
    diffs = hyb_v - base_v

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = diffs[indices].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    p_le_zero = float(np.mean(boot_means <= 0.0))
    p_ge_zero = float(np.mean(boot_means >= 0.0))
    p_value = float(min(1.0, 2.0 * min(p_le_zero, p_ge_zero)))

    return {
        "n": n,
        "baseline_mean": float(np.mean(base_v)),
        "hybrid_mean": float(np.mean(hyb_v)),
        "delta": float(np.mean(diffs)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
    }


def compare_prediction_dfs(
    base_df: pd.DataFrame,
    hyb_df: pd.DataFrame,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Align baseline and hybrid predictions on common question IDs and run paired bootstrap across metrics.
    Returns:
    - tuple (summary_df, meta) with per-metric statistics and question alignment counts
    """
    base_q = extract_per_question_metrics(base_df)
    hyb_q = extract_per_question_metrics(hyb_df)

    merged = pd.merge(
        base_q,
        hyb_q,
        on="ID",
        how="inner",
        suffixes=("_base", "_hyb"),
    )

    meta = {
        "baseline_questions": int(len(base_q)),
        "hybrid_questions": int(len(hyb_q)),
        "aligned_questions": int(len(merged)),
    }
    if (
        meta["aligned_questions"] != meta["baseline_questions"]
        or meta["aligned_questions"] != meta["hybrid_questions"]
    ):
        print(
            f"[WARN] Question ID mismatch: baseline={meta['baseline_questions']}, "
            f"hybrid={meta['hybrid_questions']}, aligned={meta['aligned_questions']}."
        )

    metrics = ("em", "f1", "correct_retrieval", "retrieval_recall", "turns")
    rows: list[dict[str, Any]] = []
    for offset, metric in enumerate(metrics):
        stats = paired_bootstrap_summary(
            merged[f"{metric}_base"].to_numpy(),
            merged[f"{metric}_hyb"].to_numpy(),
            n_bootstrap=n_bootstrap,
            seed=seed + offset,
        )
        rows.append({"metric": metric, **stats})

    summary_cols = [
        "metric",
        "n",
        "baseline_mean",
        "hybrid_mean",
        "delta",
        "ci_low",
        "ci_high",
        "p_value",
    ]
    return pd.DataFrame(rows, columns=summary_cols), meta

def main(argv: Optional[list[str]] = None) -> None:
    """
    Run end-to-end comparison between baseline and hybrid prediction CSVs and export reports.
    Raises FileNotFoundError if either input CSV path does not exist.
    """
    args = parse_args(argv)

    for label, path in (
        ("Baseline CSV", args.baseline_csv),
        ("Hybrid CSV", args.hybrid_csv),
    ):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} not found: {path}")

    base_df = pd.read_csv(args.baseline_csv)
    hyb_df = pd.read_csv(args.hybrid_csv)

    summary_df, alignment = compare_prediction_dfs(
        base_df,
        hyb_df,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )

    base_runtime = parse_runtime_log(args.baseline_log)
    hyb_runtime = parse_runtime_log(args.hybrid_log)
    runtime = {
        args.baseline_name: base_runtime,
        args.hybrid_name: hyb_runtime,
    }

    print(
        f"\n===== Run Comparison: {args.baseline_name} vs {args.hybrid_name} ====="
    )
    print(
        f"Questions -> {args.baseline_name}: {alignment['baseline_questions']} | "
        f"{args.hybrid_name}: {alignment['hybrid_questions']} | "
        f"aligned: {alignment['aligned_questions']}"
    )
    print(
        f"Paired Bootstrap -> n_bootstrap={args.n_bootstrap}, seed={args.seed}\n"
    )
    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    if base_runtime or hyb_runtime:
        print("\n===== Runtime & CUDA Memory =====")
        all_keys = list(dict.fromkeys([*base_runtime.keys(), *hyb_runtime.keys()]))
        for key in all_keys:
            b_val = base_runtime.get(key)
            h_val = hyb_runtime.get(key)
            parts = [f"{key}:"]
            if b_val is not None:
                parts.append(f"{args.baseline_name}={b_val:.2f}")
            if h_val is not None:
                parts.append(f"{args.hybrid_name}={h_val:.2f}")
            if b_val is not None and h_val is not None:
                parts.append(f"delta={h_val - b_val:+.2f}")
            print("  " + " | ".join(parts))

    if args.output_csv:
        os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
        summary_df.to_csv(args.output_csv, index=False)
        print(f"\n[INFO] Saved comparison CSV to {args.output_csv}")

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        payload = {
            "baseline_name": args.baseline_name,
            "hybrid_name": args.hybrid_name,
            "baseline_csv": args.baseline_csv,
            "hybrid_csv": args.hybrid_csv,
            "n_bootstrap": args.n_bootstrap,
            "seed": args.seed,
            "alignment": alignment,
            "metrics": summary_df.to_dict(orient="records"),
            "runtime": runtime,
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Saved comparison JSON to {args.output_json}")


if __name__ == "__main__":
    main()