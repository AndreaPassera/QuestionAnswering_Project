import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Optional, Sequence

import pandas as pd

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from extensions.hybrid_retrieval.e5_reranker import E5Reranker
from extensions.hybrid_retrieval.query_variants import (
    VALID_QUERY_MODES,
    build_e5_query,
)
from extensions.hybrid_retrieval.scoring import (
    VALID_SCORING_MODES,
    compute_hybrid_scores,
)
from utils.e5_utils import build_kirag_style_document
from utils.evaluation import normalize_answer


def _str_to_bool(value: str) -> bool:
    """ 
    Helper that returns the bool value given a string.
    Returns:
    - True for ("true", "1", "yes")
    - False for ("false", "0", "no")
    Raises ArgumentTypeError on any other string.
    """
    normalized = str(value).strip().lower()
    if normalized in ("true", "1", "yes"):
        return True
    if normalized in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(
        f"Invalid boolean value '{value}'. Expected one of: true, 1, yes, false, 0, no."
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """
    Parse and validate CLI arguments for offline reranking ablation.
    Returns:
    - argparse.Namespace with I/O paths, ablation grid options, and E5 settings
    Raises ValueError if any numeric hyperparameter is out of its valid range.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run offline BM25 + E5 reranking ablations over dumped JSONL "
            "candidate pools and evaluate retrieval metrics across scoring, "
            "query formulation, and formatting configurations."
        )
    )

    # Input / Output
    parser.add_argument(
        "--dump_path",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to JSONL candidate dump file(s).",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="logs/offline_ablation_results.csv",
        help="Where to write the summary CSV table.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional path to save the full JSON summary.",
    )

    # Ablation grid
    parser.add_argument("--top_k", type=int, default=6)
    parser.add_argument(
        "--bm25_top_k_list",
        type=int,
        nargs="+",
        default=[50],
        help="First-stage BM25 pool sizes to evaluate.",
    )
    parser.add_argument(
        "--scoring_modes",
        type=str,
        nargs="+",
        choices=list(VALID_SCORING_MODES),
        default=list(VALID_SCORING_MODES),
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.2, 0.3, 0.5, 0.7],
        help="BM25 weights for scoring_mode='linear'.",
    )
    parser.add_argument(
        "--rrf_ks",
        type=int,
        nargs="+",
        default=[20, 60],
        help="Smoothing constants for scoring_mode='rrf'.",
    )
    parser.add_argument(
        "--query_modes",
        type=str,
        nargs="+",
        choices=list(VALID_QUERY_MODES),
        default=list(VALID_QUERY_MODES),
    )
    parser.add_argument(
        "--kirag_formats",
        type=_str_to_bool,
        nargs="+",
        default=[True],
        help="Passage formatting options ('true' and/or 'false').",
    )
    parser.add_argument(
        "--skip_turn0_options",
        type=_str_to_bool,
        nargs="+",
        default=[False, True],
        help="Whether to keep BM25 order on turn 0 ('false' and/or 'true').",
    )

    # E5 configuration (aligned with inference_bm25_e5_hybrid.py)
    parser.add_argument("--e5_model", type=str, default="intfloat/e5-base-v2")
    parser.add_argument("--e5_device", type=str, default=None)
    parser.add_argument("--e5_batch_size", type=int, default=32)
    parser.add_argument("--e5_max_length", type=int, default=512)
    parser.add_argument("--no_e5_fp16", action="store_true", default=False)
    parser.add_argument("--no_e5_cache", action="store_true", default=False)

    # Debug / Output control
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument("--sort_by", type=str, default="recall_at_k")
    parser.add_argument("--top_n_print", type=int, default=15)

    args = parser.parse_args(argv)

    if args.top_k <= 0:
        raise ValueError(f"Expected --top_k > 0, got {args.top_k}.")
    if any(x <= 0 for x in args.bm25_top_k_list):
        raise ValueError(
            f"Expected all --bm25_top_k_list values > 0, got {args.bm25_top_k_list}."
        )
    if any(x < 0.0 or x > 1.0 for x in args.alphas):
        raise ValueError(
            f"Expected all --alphas values in [0.0, 1.0], got {args.alphas}."
        )
    if any(x <= 0 for x in args.rrf_ks):
        raise ValueError(
            f"Expected all --rrf_ks values > 0, got {args.rrf_ks}."
        )
    if args.max_records is not None and args.max_records <= 0:
        raise ValueError(
            f"Expected --max_records > 0, got {args.max_records}."
        )

    return args


def load_dump_records(
    dump_paths: Sequence[str],
    max_records: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    Load dumped BM25 candidate pool records from one or more JSONL files.
    Returns:
    - list of parsed JSON record dicts (up to max_records if provided)
    Raises FileNotFoundError if a file is missing, or ValueError on malformed JSON.
    """
    records: list[dict[str, Any]] = []
    for path in dump_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Candidate dump file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            for line_num, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue

                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Malformed JSON at line {line_num} of '{path}': {exc}"
                    ) from exc

                records.append(rec)
                if max_records is not None and len(records) >= max_records:
                    return records

    return records


def normalize_gold_titles(gold_docs: Optional[Sequence[Any]]) -> set[str]:
    """
    Normalize gold document titles using utils.evaluation.normalize_answer.
    Returns:
    - set of non-empty normalized gold title strings
    """
    if not gold_docs: 
        return set()

    norm_title = set()
    for title in gold_docs: 
        norm = normalize_answer(title)
        if norm: 
            norm_title.add(norm)

    return norm_title


def evaluate_single_ranking(
    ranked_titles: Sequence[str],
    gold_norm_set: set[str],
    top_k: int,
) -> Optional[dict[str, float]]:
    """
    Compute Hit@k, Recall@k, AllGold@k, and MRR@k for one ranked title list.
    Returns:
    - dict with keys ("hit", "recall", "all_gold", "mrr"), or None if gold_norm_set is empty
    """
    if not gold_norm_set:
        return None

    top_norm_titles = [normalize_answer(t) for t in ranked_titles[:top_k]]
    top_set = set(top_norm_titles)

    matched = gold_norm_set.intersection(top_set)

    hit = 1.0 if matched else 0.0
    recall = len(matched) / len(gold_norm_set)
    all_gold = 1.0 if gold_norm_set.issubset(top_set) else 0.0
    mrr = 0.0
    for rank, norm_title in enumerate(top_norm_titles, start=1):
        if norm_title in gold_norm_set:
            mrr = 1.0 / rank 
            break

    return {
    "hit": hit,
    "recall": recall,
    "all_gold": all_gold,
    "mrr": mrr,
}


def evaluate_config_predictions(
    records: Sequence[dict[str, Any]],
    ranked_titles_per_record: Sequence[list[str]],
    top_k: int,
) -> dict[str, Any]:
    """
    Aggregate per-turn (all, turn 0, turn >= 1) and cumulative per-question metrics.
    Returns:
    - dict of counts and averaged retrieval metrics for one ablation configuration
    """
    buckets: dict[str, list[dict[str, float]]] = {"all": [], "turn0": [], "turn1p": []}
    question_gold: dict[str, set[str]] = {}
    question_retrieved: dict[str, set[str]] = defaultdict(set)

    for idx, (rec, ranked_titles) in enumerate(zip(records, ranked_titles_per_record)):
        gold_set = normalize_gold_titles(rec.get("gold_docs"))
        if not gold_set: 
            continue

        metrics = evaluate_single_ranking(ranked_titles, gold_set, top_k=top_k)
        if metrics is None:
             continue

        turn = int(rec.get("turn", 0))
        buckets["all"].append(metrics)
        if turn == 0:
            buckets["turn0"].append(metrics)
        else:
            buckets["turn1p"].append(metrics)

        qid = str(rec.get("id")) if rec.get("id") is not None else f"__row_{idx}"

        question_gold[qid] = gold_set

        for title in ranked_titles[:top_k]: 
            norm_t = normalize_answer(title)
            if norm_t: 
                question_retrieved[qid].add(norm_t)

    def _mean(items: list[dict[str, float]], key: str) -> float:
        if not items: 
            return float("nan")

        else:
            return sum(x[key] for x in items) / len(items)

    cum_recalls: list[float] = []
    cum_hits: list[float] = []
    cum_all_golds: list[float] = []
    for qid, gset in question_gold.items():
        rset = question_retrieved[qid]
        matched = gset.intersection(rset)
        cum_recalls.append(len(matched) / len(gset))
        cum_hits.append(1.0 if matched else 0.0)
        cum_all_golds.append(1.0 if gset.issubset(rset) else 0.0)

    n_q = len(question_gold)
    return {
        "num_eval_turns": len(buckets["all"]),
        "num_turn0": len(buckets["turn0"]),
        "num_turn1p": len(buckets["turn1p"]),
        "num_questions": n_q,
        "recall_at_k": _mean(buckets["all"], "recall"),
        "hit_at_k": _mean(buckets["all"], "hit"),
        "all_gold_at_k": _mean(buckets["all"], "all_gold"),
        "mrr_at_k": _mean(buckets["all"], "mrr"),
        "turn0_recall_at_k": _mean(buckets["turn0"], "recall"),
        "turn0_mrr_at_k": _mean(buckets["turn0"], "mrr"),
        "turn1p_recall_at_k": _mean(buckets["turn1p"], "recall"),
        "turn1p_mrr_at_k": _mean(buckets["turn1p"], "mrr"),
        "cum_recall": (sum(cum_recalls) / n_q) if n_q else float("nan"),
        "cum_hit": (sum(cum_hits) / n_q) if n_q else float("nan"),
        "cum_all_gold": (sum(cum_all_golds) / n_q) if n_q else float("nan"),
    }


def precompute_e5_scores(
    records: Sequence[dict[str, Any]],
    reranker: Any,
    query_modes: Sequence[str],
    kirag_formats: Sequence[bool],
    max_pool_k: int,
) -> dict[tuple[str, bool], list[list[float]]]:
    """
    Compute raw E5 similarity scores once per (query_mode, use_kirag_format).
    Returns:
    - dict mapping (query_mode, use_kirag_format) to a per-record list of float scores
    """
    score_cache: dict[tuple[str, bool], list[list[float]]] = {}

    for use_kirag in kirag_formats:
        prepared_passages: list[list[str]] = []
        prepared_cache_keys: list[list[Optional[tuple[str, bool]]]] = []

        for rec in records:
            cands = (rec.get("candidates") or [])[:max_pool_k]
            if use_kirag:
                passages = [
                    build_kirag_style_document(c.get("title", ""), c.get("text", ""))
                    for c in cands
                ]
            else:
                passages = [str(c.get("text") or "").strip() for c in cands]

            cache_keys = [
                (str(c["doc_id"]), use_kirag) if c.get("doc_id") is not None else None
                for c in cands
            ]
            prepared_passages.append(passages)
            prepared_cache_keys.append(cache_keys)

        for qmode in query_modes:
            scores_for_mode: list[list[float]] = []
            for rec, passages, cache_keys in zip(
                records, prepared_passages, prepared_cache_keys
            ):
                if not passages:
                    scores_for_mode.append([])
                    continue

                e5_query = build_e5_query(
                    question=rec.get("question", ""),
                    missing_facts=rec.get("missing_facts"),
                    mode=qmode,
                    turn=int(rec.get("turn", 0)),
                    dataset_name=rec.get("dataset_name"),
                )
                scores = reranker.score_passages(
                    e5_query,
                    passages,
                    cache_keys=cache_keys,
                )
                scores_for_mode.append([float(s) for s in scores])

            score_cache[(qmode, use_kirag)] = scores_for_mode

    return score_cache


def build_scoring_grid(
    scoring_modes: Sequence[str],
    alphas: Sequence[float],
    rrf_ks: Sequence[int],
) -> list[tuple[str, Optional[float], Optional[int]]]:
    """
    Expand valid (scoring_mode, alpha, rrf_k) tuples without redundant sweeps.
    Returns:
    - list of (scoring_mode, alpha, rrf_k) triples
    """
    grid: list[tuple[str, Optional[float], Optional[int]]] = []
    for mode in scoring_modes:
        if mode == "e5_only":
            grid.append(("e5_only", None, None))
        elif mode == "linear":
            for alpha in alphas:
                grid.append(("linear", float(alpha), None))
        elif mode == "rrf":
            for rrf_k in rrf_ks:
                grid.append(("rrf", None, int(rrf_k)))
    return grid


def run_ablation(
    records: Sequence[dict[str, Any]],
    reranker: Any,
    top_k: int = 6,
    bm25_top_k_list: Sequence[int] = (50,),
    scoring_modes: Sequence[str] = VALID_SCORING_MODES,
    alphas: Sequence[float] = (0.2, 0.3, 0.5, 0.7),
    rrf_ks: Sequence[int] = (20, 60),
    query_modes: Sequence[str] = VALID_QUERY_MODES,
    kirag_formats: Sequence[bool] = (True,),
    skip_turn0_options: Sequence[bool] = (False, True),
) -> pd.DataFrame:
    """
    Evaluate BM25 baseline, Oracle@pool ceilings, and the full E5 reranking grid.
    Returns:
    - pandas.DataFrame with one row per evaluated configuration (empty if records is empty)
    """
    if not records:
        return pd.DataFrame()

    unique_pools = sorted(set(int(k) for k in bm25_top_k_list))
    max_pool_k = max(unique_pools)

    rows: list[dict[str, Any]] = []

    # BM25 Baseline (original dumped rank order)
    bm25_titles_all = [
        [c.get("title", "") for c in (rec.get("candidates") or [])]
        for rec in records
    ]
    bm25_metrics = evaluate_config_predictions(records, bm25_titles_all, top_k=top_k)
    rows.append(
        {
            "config_name": "bm25_baseline",
            "is_reranked": False,
            "bm25_top_k": top_k,
            "scoring_mode": "bm25_only",
            "alpha": None,
            "rrf_k": None,
            "query_mode": None,
            "use_kirag_format": None,
            "skip_rerank_turn0": None,
            **bm25_metrics,
        }
    )

    # Oracle@pool upper bounds (maximum recall achievable inside each BM25 pool)
    for pool_k in unique_pools:
        pool_titles = [titles[:pool_k] for titles in bm25_titles_all]
        oracle_metrics = evaluate_config_predictions(records, pool_titles, top_k=pool_k)
        rows.append(
            {
                "config_name": f"oracle_pool@{pool_k}",
                "is_reranked": False,
                "bm25_top_k": pool_k,
                "scoring_mode": "oracle_pool",
                "alpha": None,
                "rrf_k": None,
                "query_mode": None,
                "use_kirag_format": None,
                "skip_rerank_turn0": None,
                **oracle_metrics,
            }
        )

    # Precompute E5 scores once per (query_mode, use_kirag_format)
    t0 = time.perf_counter()
    e5_score_cache = precompute_e5_scores(
        records=records,
        reranker=reranker,
        query_modes=query_modes,
        kirag_formats=kirag_formats,
        max_pool_k=max_pool_k,
    )
    score_elapsed = time.perf_counter() - t0
    print(
        f"[INFO] Precomputed E5 scores for {len(records)} records x "
        f"{len(query_modes)} query mode(s) x {len(kirag_formats)} format(s) "
        f"in {score_elapsed:.2f}s."
    )

    bm25_scores_per_rec = [
        [
            float(c["score"]) if c.get("score") is not None else 0.0
            for c in (rec.get("candidates") or [])[:max_pool_k]
        ]
        for rec in records
    ]
    titles_per_rec = [
        [c.get("title", "") for c in (rec.get("candidates") or [])[:max_pool_k]]
        for rec in records
    ]
    turns_per_rec = [int(rec.get("turn", 0)) for rec in records]

    scoring_grid = build_scoring_grid(scoring_modes, alphas, rrf_ks)

    # Sweep all reranking configs rapidly on CPU
    for pool_k in unique_pools:
        for use_kirag in kirag_formats:
            for qmode in query_modes:
                e5_scores_list = e5_score_cache[(qmode, use_kirag)]
                for scoring_mode, alpha, rrf_k in scoring_grid:
                    for skip_t0 in skip_turn0_options:
                        ranked_titles_all: list[list[str]] = []

                        for bm25_s_full, e5_s_full, cand_titles_full, turn in zip(
                            bm25_scores_per_rec,
                            e5_scores_list,
                            titles_per_rec,
                            turns_per_rec,
                        ):
                            bm25_s = bm25_s_full[:pool_k]
                            e5_s = e5_s_full[:pool_k]
                            cand_titles = cand_titles_full[:pool_k]

                            if not cand_titles or (skip_t0 and turn == 0):
                                ranked_titles_all.append(cand_titles)
                                continue

                            hybrid_scores = compute_hybrid_scores(
                                bm25_s,
                                e5_s,
                                mode=scoring_mode,
                                alpha=alpha if alpha is not None else 0.5,
                                rrf_k=rrf_k if rrf_k is not None else 60,
                            )
                            order = sorted(
                                range(len(cand_titles)),
                                key=lambda idx: hybrid_scores[idx],
                                reverse=True,
                            )
                            ranked_titles_all.append([cand_titles[idx] for idx in order])

                        metrics = evaluate_config_predictions(
                            records,
                            ranked_titles_all,
                            top_k=top_k,
                        )
                        param_tag = (
                            f"a{alpha:g}"
                            if scoring_mode == "linear" and alpha is not None
                            else (
                                f"k{rrf_k}"
                                if scoring_mode == "rrf" and rrf_k is not None
                                else "raw"
                            )
                        )
                        kirag_tag = "kirag" if use_kirag else "plain"
                        t0_tag = "skipT0" if skip_t0 else "allT"
                        config_name = (
                            f"p{pool_k}_{scoring_mode}_{param_tag}_{qmode}_{kirag_tag}_{t0_tag}"
                        )
                        rows.append(
                            {
                                "config_name": config_name,
                                "is_reranked": True,
                                "bm25_top_k": pool_k,
                                "scoring_mode": scoring_mode,
                                "alpha": alpha,
                                "rrf_k": rrf_k,
                                "query_mode": qmode,
                                "use_kirag_format": use_kirag,
                                "skip_rerank_turn0": skip_t0,
                                **metrics,
                            }
                        )

    return pd.DataFrame(rows)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    records = load_dump_records(args.dump_path, max_records=args.max_records)
    if not records:
        print("[WARN] No records found in dump file(s). Exiting.")
        return
    
    reranker = E5Reranker(
        model_name=args.e5_model,
        device=args.e5_device,
        batch_size=args.e5_batch_size,
        max_length=args.e5_max_length,
        use_fp16=not args.no_e5_fp16,
        enable_cache=not args.no_e5_cache
        )

    df = run_ablation(
        records=records,
        reranker=reranker,
        top_k=args.top_k,
        bm25_top_k_list=args.bm25_top_k_list,
        scoring_modes=args.scoring_modes,
        alphas=args.alphas,
        rrf_ks=args.rrf_ks,
        query_modes = args.query_modes, 
        kirag_formats = args.kirag_formats, 
        skip_turn0_options = args.skip_turn0_options
    )

    sort_col = args.sort_by if args.sort_by in df.columns else "recall_at_k"
    df_sorted = df.sort_values(
        by=["is_reranked", sort_col],
        ascending=[True, False],
        na_position="last",
    ).reset_index(drop=True)

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    df_sorted.to_csv(args.output_csv, index=False)
    print(f"[INFO] Saved ablation results to {args.output_csv}")

    cache_stats = {
        "enabled": reranker.enable_cache,
        "hits": reranker.cache_hits,
        "misses": reranker.cache_misses,
        "size": len(reranker._doc_cache),
    }
    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        payload = {
            "dump_paths": args.dump_path,
            "num_records": len(records),
            "top_k": args.top_k,
            "e5_model": args.e5_model,
            "cache_stats": cache_stats,
            "results": df_sorted.to_dict(orient="records"),
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Saved JSON summary to {args.output_json}")

    display_cols = [
        "config_name",
        "recall_at_k",
        "hit_at_k",
        "all_gold_at_k",
        "mrr_at_k",
        "turn0_recall_at_k",
        "turn1p_recall_at_k",
        "cum_all_gold",
    ]
    baselines = df_sorted[~df_sorted["is_reranked"]]
    reranked_top = (
        df_sorted[df_sorted["is_reranked"]]
        .sort_values(by=sort_col, ascending=False, na_position="last")
        .head(args.top_n_print)
    )

    print("\n===== Baselines & Oracle Pool Ceilings =====")
    print(
        baselines[display_cols].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        f"\n===== Top {len(reranked_top)} Reranking Configs (sorted by {sort_col}) ====="
    )
    print(
        reranked_top[display_cols].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        f"\n[INFO] E5 Cache Stats: hits={cache_stats['hits']}, "
        f"misses={cache_stats['misses']}, unique_docs={cache_stats['size']}"
    )
    print(
        "[NOTE] Cumulative per-question metrics (cum_*) are fixed-trajectory offline proxies: "
        "in live multi-turn runs, changing turn-0 documents also changes downstream Gate missing_facts."
    )

if __name__ == "__main__":
    main()