# -*- coding: utf-8 -*-
import argparse
import json
import os
import pickle
import re
import sys
import time
from typing import Any, Optional

import pandas as pd
import torch
from accelerate import Accelerator
from openai import OpenAI

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extensions.hybrid_retrieval.e5_reranker import E5Reranker
from extensions.hybrid_retrieval.query_variants import (
    VALID_QUERY_MODES,
    build_e5_query,
)
from extensions.hybrid_retrieval.scoring import VALID_SCORING_MODES
from utils.corpus_selection import (
    SUPPORTED_DATASETS,
    get_bm25_resource_paths,
    infer_dataset_name,
)
from utils.evaluation import exact_match_multiple, normalize_answer
from utils.prompt_template import (
    SELECTOR_SYSTEM_PROMPT,
    SUFF_SYSTEM_PROMPT,
    TRIVIAQA_FORCE_ANSWER_PROMPT,
    TRIVIAQA_SELECTOR_SYSTEM_PROMPT,
    force_answer_prompt,
)
from utils.text_processing import (
    extract_evidence_global_ids,
    extract_final_answer_and_rationale,
    extract_gap_items,
    safe_literal_eval,
)

try:
    import pysbd

    _PYSBD_OK = True
    _PYSBD_SEGMENTER = pysbd.Segmenter(language="en", clean=False)
except Exception:
    pysbd = None
    _PYSBD_OK = False
    _PYSBD_SEGMENTER = None

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_JSON_RE = re.compile(r"\{.*\}", re.S)

CSV_COLUMNS = [
    "ID",
    "Turn",
    "Reasoner Task Content",
    "Evidence Context So Far",
    "Raw Retrieved Docs",
    "Gate Output",
    "SuffMissingFacts",
    "Reasoner Answer",
    "Gold Answer",
    "Correct Answer",
    "Gold Retrieved Docs",
    "Retrieved Titles So Far",
    "Correct Retrieval",
]

accelerator = None
tokenizer = None
model = None
gate_tokenizer = None
gate_model = None
searcher = None
corpus = None
e5_reranker = None
MODEL = None


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-turn S2G-RAG with optional BM25 + E5 hybrid reranking "
            "and candidate dumping for offline ablations."
        )
    )

    # --- Standard S2G-RAG arguments (aligned with inference_bm25.py) ---
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument(
        "--dataset_name",
        type=str,
        choices=list(SUPPORTED_DATASETS),
        default=None,
    )
    parser.add_argument("--input_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--log_path", type=str, default=None)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument(
        "--question_type",
        type=str,
        choices=["MCQ", "OEQ", "MATH"],
        default="OEQ",
    )
    parser.add_argument("--gpt", action="store_true", default=False)
    parser.add_argument("--top_docs", type=int, default=6)
    parser.add_argument("--remove_repeat_docs", action="store_true", default=False)
    parser.add_argument("--no_4bit", action="store_true", default=False)
    parser.add_argument("--resume", action="store_true", default=False)

    # --- Extension 2d: Hybrid BM25 + E5 reranking arguments ---
    parser.add_argument("--use_e5_rerank", action="store_true", default=False)
    parser.add_argument("--bm25_top_k", type=int, default=50)
    parser.add_argument(
        "--scoring_mode",
        type=str,
        choices=list(VALID_SCORING_MODES),
        default="e5_only",
    )
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rrf_k", type=int, default=60)
    parser.add_argument(
        "--e5_query_mode",
        type=str,
        choices=list(VALID_QUERY_MODES),
        default="q1_sym",
    )
    parser.add_argument("--e5_model", type=str, default="intfloat/e5-base-v2")
    parser.add_argument("--e5_device", type=str, default=None)
    parser.add_argument("--e5_batch_size", type=int, default=32)
    parser.add_argument("--e5_max_length", type=int, default=512)
    parser.add_argument("--no_e5_fp16", action="store_true", default=False)
    parser.add_argument("--no_e5_cache", action="store_true", default=False)
    parser.add_argument("--no_kirag_format", action="store_true", default=False)
    parser.add_argument("--skip_rerank_turn0", action="store_true", default=False)
    parser.add_argument("--dump_candidates_path", type=str, default=None)

    args = parser.parse_args(argv)

    if args.top_docs <= 0:
        raise ValueError(f"--top_docs must be > 0, got {args.top_docs}")
    if args.bm25_top_k <= 0:
        raise ValueError(f"--bm25_top_k must be > 0, got {args.bm25_top_k}")
    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError(f"--alpha must be in [0.0, 1.0], got {args.alpha}")
    if args.rrf_k <= 0:
        raise ValueError(f"--rrf_k must be > 0, got {args.rrf_k}")

    return args


def get_selector_system_prompt(dataset_name):
    """Choose a selector prompt that matches the dataset's evidence style."""
    if str(dataset_name or "").strip().lower() == "triviaqa":
        return TRIVIAQA_SELECTOR_SYSTEM_PROMPT
    return SELECTOR_SYSTEM_PROMPT


def get_answer_system_prompt(dataset_name):
    """Choose an answer-generation prompt that matches the dataset's answer style."""
    if str(dataset_name or "").strip().lower() == "triviaqa":
        return TRIVIAQA_FORCE_ANSWER_PROMPT
    return force_answer_prompt


def safe_json_load(text: str):
    """Parse JSON robustly, including fenced code blocks."""
    if not text:
        return None

    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except Exception:
        match = _JSON_RE.search(text)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None


def split_wiki_sentences(text: str):
    """Split Wikipedia-like text into sentences."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    paragraphs = re.split(r"\n\s*\n+", text)
    sentences = []

    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        cjk_count = len(_CJK_RE.findall(paragraph))
        if cjk_count > 0 and (cjk_count / max(1, len(paragraph))) > 0.02:
            parts = re.split(r"(?<=[。！？!?])", paragraph)
            sentences.extend(x.strip() for x in parts if x and x.strip())
            continue

        if _PYSBD_OK:
            parts = _PYSBD_SEGMENTER.segment(paragraph)
            sentences.extend(x.strip() for x in parts if x and x.strip())
        else:
            parts = re.split(r"(?<=[.!?])\s+|[\n]+", paragraph)
            sentences.extend(x.strip() for x in parts if x and x.strip())

    return sentences


def concat_raw_retrieved_docs(titles, texts):
    """Concatenate raw retrieved documents before sentence selection."""
    blocks = []
    for title, raw_text in zip(titles or [], texts or []):
        if not raw_text:
            continue
        blocks.append(f"[{title or 'N/A'}]\n{raw_text.strip()}")
    return "\n\n---\n\n".join(blocks)


def call_reasoner_batch(
    system_prefixes,
    task_contents,
    gpt=False,
    temperature=0.6,
    top_p=0.9,
    max_new_tokens=256,
    do_sample=True,
):
    """Run the main reasoner model and return decoded outputs."""
    if isinstance(system_prefixes, str):
        messages = [
            [
                {"role": "system", "content": system_prefixes},
                {"role": "user", "content": task_content},
            ]
            for task_content in task_contents
        ]
    else:
        messages = [
            [
                {"role": "system", "content": system_prefix},
                {"role": "user", "content": task_content},
            ]
            for task_content, system_prefix in zip(task_contents, system_prefixes)
        ]

    if gpt:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Please set OPENAI_API_KEY.")

        client = OpenAI(
            base_url="https://api.openai.com/v1",
            api_key=api_key,
        )

        outputs = []
        for message in messages:
            response = client.chat.completions.create(
                model=MODEL,
                messages=message,
                temperature=temperature,
                max_tokens=max_new_tokens,
                stop=None,
            )
            outputs.append(response.choices[0].message.content)
        return outputs

    prompts = [
        tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        for msgs in messages
    ]
    inputs = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(accelerator.device)

    with torch.no_grad():
        generated = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = generated[:, prompt_len:]
    decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    return [text.strip() for text in decoded]


def build_suff_user_prompt(question: str, context: str) -> str:
    return f"""QUESTION:
{question}

CONTEXT:
{context}

Please ONLY use the above CONTEXT as evidence.
Decide whether it is sufficient, and if not, list the missing facts
in the required JSON format."""


def call_suff_gate_batch(questions, evidence_contexts, gate_model_obj, gate_tokenizer_obj, max_new_tokens=256):
    """Run the sufficiency gate using only accumulated evidence context, and return sufficiency flags plus missing facts."""
    messages_batch = []
    for question, context in zip(questions, evidence_contexts):
        messages_batch.append(
            [
                {"role": "system", "content": SUFF_SYSTEM_PROMPT},
                {"role": "user", "content": build_suff_user_prompt(question, context)},
            ]
        )

    prompts = [
        gate_tokenizer_obj.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        for msgs in messages_batch
    ]
    inputs = gate_tokenizer_obj(
        prompts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(accelerator.device)

    with torch.no_grad():
        outputs = gate_model_obj.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = outputs[:, prompt_len:]
    texts = gate_tokenizer_obj.batch_decode(generated_ids, skip_special_tokens=True)

    verdicts = []
    missing_facts_batch = []

    for assistant_text in texts:
        parsed = safe_json_load((assistant_text or "").strip())
        if not isinstance(parsed, dict):
            verdicts.append(False)
            missing_facts_batch.append([])
            continue

        sufficient = bool(parsed.get("sufficient", False))
        missing_facts = extract_gap_items(parsed)
        if sufficient or not isinstance(missing_facts, list):
            missing_facts = []

        verdicts.append(sufficient)
        missing_facts_batch.append(missing_facts)

    return verdicts, missing_facts_batch


def build_query_from_missing(question, missing_facts, max_facts=None, dataset_name=None):
    """Build a retrieval query from missing facts."""
    if max_facts is None:
        max_facts = 1 if str(dataset_name or "").strip().lower() == "triviaqa" else 3

    if not missing_facts:
        return question

    phrases = []
    for item in missing_facts[:max_facts]:
        if not isinstance(item, dict):
            continue

        target = (item.get("target") or "").strip()
        slot = (item.get("slot") or "").strip()
        description = (item.get("description") or "").strip()

        if target and slot:
            phrases.append(f"{target} {slot}")
        elif description:
            phrases.append(description)

    return question if not phrases else question + " " + " ".join(phrases)


def should_force_first_retrieval(turn, evidence_context, verdict):
    """Force one retrieval when the first-turn gate is overconfident on empty evidence."""
    return turn == 0 and bool(verdict) and not str(evidence_context or "").strip()


def format_missing_facts_for_selector(missing_facts, max_facts=3) -> str:
    """Format missing-fact hints for the selector prompt."""
    if not missing_facts:
        return "None."

    lines = []
    for item in missing_facts[:max_facts]:
        if not isinstance(item, dict):
            continue

        category = (item.get("category") or "").strip()
        target = (item.get("target") or "").strip()
        slot = (item.get("slot") or "").strip()
        description = (item.get("description") or "").strip()

        core = f"{target} {slot}".strip() if target and slot else description
        if core:
            lines.append(f"- [{category or 'other'}] {core}")

    return "\n".join(lines) if lines else "None."


def concat_and_pick_sentences_batch(
    questions,
    titles_batch,
    texts_batch,
    missing_facts_batch=None,
    dataset_name=None,
    gpt=False,
    return_top_k=6,
    max_sents_per_doc=40,
):
    """Select sentence-level evidence from retrieved documents."""
    tasks = []
    index_maps = []

    if missing_facts_batch is None:
        missing_facts_batch = [[] for _ in questions]

    for i, (titles, texts) in enumerate(zip(titles_batch, texts_batch)):
        question = questions[i]
        missing_facts = missing_facts_batch[i]

        sentences = []
        for doc_idx, (title, raw_text) in enumerate(zip(titles, texts)):
            if not raw_text or raw_text.strip() == "No results found.":
                continue

            parts = split_wiki_sentences(raw_text)
            if max_sents_per_doc is not None:
                parts = parts[:max_sents_per_doc]

            for local_sid, sentence_text in enumerate(parts, start=1):
                sentences.append((doc_idx, local_sid, title or "N/A", sentence_text))

        if not sentences:
            tasks.append(None)
            index_maps.append({})
            continue

        numbered_lines = []
        id_map = {}
        for global_id, (doc_idx, local_sid, title, sentence_text) in enumerate(sentences, start=1):
            numbered_lines.append(f"[{global_id}] ({title} | s#{local_sid}) {sentence_text}")
            id_map[global_id] = (doc_idx, local_sid)

        hints = format_missing_facts_for_selector(missing_facts, max_facts=3)
        user_prompt = (
            f"ORIGINAL QUESTION:\n{question}\n\n"
            f"MISSING FACTS TO FILL:\n{hints}\n\n"
            f"NUMBERED SENTENCES FROM RETRIEVED DOCUMENTS:\n"
            + "\n".join(numbered_lines)
            + "\n\n"
            + f"You may select up to {return_top_k} sentences.\n"
            + 'Return ONLY JSON with "evidence_global_ids".'
        )

        tasks.append(user_prompt)
        index_maps.append(id_map)

    tasks_to_call = [task for task in tasks if task is not None]
    outputs = []
    if tasks_to_call:
        outputs = call_reasoner_batch(
            system_prefixes=get_selector_system_prompt(dataset_name),
            task_contents=tasks_to_call,
            gpt=gpt,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=64,
            do_sample=False,
        )

    picked_ids_batch = []
    output_ptr = 0

    for i, titles in enumerate(titles_batch):
        if tasks[i] is None:
            picked_ids_batch.append([[] for _ in titles])
            continue

        raw_output = (outputs[output_ptr] or "").strip()
        output_ptr += 1

        parsed = safe_json_load(raw_output)
        if not isinstance(parsed, dict):
            parsed = {}

        global_ids = []
        values = extract_evidence_global_ids(parsed)
        if isinstance(values, list):
            for value in values:
                try:
                    value = int(value)
                    if value >= 1:
                        global_ids.append(value)
                except Exception:
                    pass

        per_doc = [[] for _ in titles]
        for global_id in global_ids:
            if global_id not in index_maps[i]:
                continue
            doc_idx, local_sid = index_maps[i][global_id]
            if 0 <= doc_idx < len(per_doc):
                per_doc[doc_idx].append(int(local_sid))

        picked_ids_batch.append([sorted(set(x)) for x in per_doc])

    return picked_ids_batch


def merge_evidence_only(titles, texts, evidence_ids_per_doc):
    """Keep only selected evidence sentences in a merged block."""
    blocks = []
    for title, raw_text, sentence_ids in zip(titles, texts, evidence_ids_per_doc):
        if not raw_text or not sentence_ids:
            continue

        sentences = split_wiki_sentences(raw_text)
        chosen = []
        for index in sentence_ids:
            if 1 <= index <= len(sentences):
                chosen.append(sentences[index - 1])

        if chosen:
            blocks.append(f"[{title or 'N/A'}] EVIDENCE:\n- " + "\n- ".join(chosen))

    return "\n\n---\n\n".join(blocks)


def append_evidence_context(previous: str, new_text: str, sep: str = "\n\n---\n\n") -> str:
    """Append new evidence text while avoiding exact duplication."""
    previous = (previous or "").strip()
    new_text = (new_text or "").strip()

    if not new_text:
        return previous
    if not previous:
        return new_text
    if new_text in previous:
        return previous
    return previous + sep + new_text


def update_task_with_evidence(task_content: str, query: str, evidence_block: str) -> str:
    """Append retrieved evidence to the task content."""
    evidence_block = (evidence_block or "").strip()
    if not evidence_block:
        return task_content
    return f"{task_content}Query: {query}\nRetrieved Document: {evidence_block}\n"


def save_results_to_csv(df: pd.DataFrame, filename: str):
    """Append results to CSV with a stable column order."""
    df = df.reindex(columns=CSV_COLUMNS)
    if not os.path.isfile(filename):
        df.to_csv(filename, index=False)
    else:
        df.to_csv(filename, mode="a", header=False, index=False)


def _load_gold_answers(row):
    """Support both 'Answer' and legacy 'Answers' columns."""
    if "Answers" in row.index:
        return safe_literal_eval(row["Answers"])
    if "Answer" in row.index:
        value = row["Answer"]
        parsed = safe_literal_eval(value)
        return parsed if isinstance(parsed, list) else [value]
    return []


def _load_gold_documents(row):
    """Load gold document titles from the CSV row."""
    if "Documents" not in row.index:
        return []
    return safe_literal_eval(row["Documents"])

def append_candidate_dump_jsonl(
    dump_path: str,
    records: list[dict[str, Any]],
) -> None:
    """Append candidate pool records to a JSONL file."""
    if not records or not dump_path: 
        return
    
    dir_path = os.path.dirname(dump_path)
    #Fallback "." if the dumping file isn't in a subdirectory
    os.makedirs(dir_path or ".", exist_ok=True)
    
    with open(dump_path, mode="a", encoding="utf-8") as f:
        for r in records: 
            f.write(f"{json.dumps(r, ensure_ascii=False, default=str)}\n")
    


def hybrid_search_batch(
    bm25_queries: list[str],
    questions: list[str],
    missing_facts_batch: list[list[dict[str, Any]]],
    all_past_doc_ids: list[list[str]],
    turn: int = 0,
    dataset_name: Optional[str] = None,
    k: int = 6,
    bm25_top_k: int = 50,
    remove_repeat_docs: bool = True,
    use_e5_rerank: bool = False,
    reranker: Optional[E5Reranker] = None,
    scoring_mode: str = "e5_only",
    alpha: float = 0.5,
    rrf_k: int = 60,
    e5_query_mode: str = "q1_sym",
    use_kirag_format: bool = True,
    skip_rerank_turn0: bool = False,
    dump_candidates_path: Optional[str] = None,
    ids: Optional[list[Any]] = None,
    gold_docs_batch: Optional[list[Any]] = None,
    searcher_obj: Any = None,
    corpus_obj: Optional[dict[str, dict[str, Any]]] = None,
) -> tuple[list[list[str]], list[list[str]], list[list[str]], dict[str, float]]:
    """Run BM25 first-stage retrieval with optional E5 reranking and JSONL dumping."""
    active_searcher = searcher_obj if searcher_obj is not None else searcher
    active_corpus = corpus_obj if corpus_obj is not None else corpus
    active_reranker = reranker if reranker is not None else e5_reranker

    if active_corpus is None or active_searcher is None:
        raise RuntimeError(
            f"Cannot run search: active_corpus is None ({active_corpus is None}), "
            f"active_searcher is None ({active_searcher is None})."
        )

    do_rerank = (
        bool(use_e5_rerank)
        and (active_reranker is not None)
        and not (skip_rerank_turn0 and turn == 0)
    )
    do_dump = bool(dump_candidates_path and dump_candidates_path.strip())

    if do_rerank or do_dump:
        pool_target = max(k, bm25_top_k)
    else:
        pool_target = k

    title_batch = []
    text_batch = []
    doc_ids_batch = []

    bm25_time = 0.0
    e5_rerank_time = 0.0

    records = []

    for i, raw_bm25_query in enumerate(bm25_queries):
        query = str(raw_bm25_query or "").strip()
        past_set = set(all_past_doc_ids[i]) if remove_repeat_docs else set()
        search_k = max(pool_target, 50) + len(past_set)

        t0 = time.perf_counter()
        hits = active_searcher.search(query, k=search_k)

        candidates = []
        seen_in_turn = set()
        for hit in hits:
            doc_id = hit.docid
            if doc_id not in active_corpus or doc_id in past_set or doc_id in seen_in_turn:
                continue

            seen_in_turn.add(doc_id)
            doc = active_corpus[doc_id]
            candidates.append(
                {
                    "doc_id": doc_id,
                    "title": doc.get("title", ""),
                    "text": doc.get("text", ""),
                    "score": float(hit.score),
                }
            )

            if len(candidates) >= pool_target:
                break

        bm25_time += time.perf_counter() - t0

        e5_query = None
        if do_rerank and candidates:
            e5_query = build_e5_query(
                question=questions[i],
                missing_facts=missing_facts_batch[i],
                mode=e5_query_mode,
                turn=turn,
                dataset_name=dataset_name,
            )

            t0 = time.perf_counter()
            output = active_reranker.rerank(
                query=e5_query,
                candidates=candidates,
                top_k=k,
                scoring_mode=scoring_mode,
                alpha=alpha,
                rrf_k=rrf_k,
                use_kirag_format=use_kirag_format,
            )
            e5_rerank_time += time.perf_counter() - t0
        else:
            output = candidates[:k]

        if do_dump:
            record = {
                "id": ids[i] if ids is not None else None,
                "turn": turn,
                "dataset_name": dataset_name,
                "question": questions[i],
                "missing_facts": missing_facts_batch[i],
                "gold_docs": (
                    list(gold_docs_batch[i])
                    if gold_docs_batch is not None and gold_docs_batch[i] is not None
                    else []
                ),
                "bm25_query": query,
                "e5_query": e5_query,
                "past_doc_ids": list(all_past_doc_ids[i]),
                "candidates": candidates,
            }
            records.append(record)

        if output:
            top_doc_ids = [doc["doc_id"] for doc in output]
            top_titles = [doc["title"] for doc in output]
            top_texts = [doc["text"] for doc in output]
        else:
            top_doc_ids = [""]
            top_titles = ["No results found."]
            top_texts = ["No results found."]

        title_batch.append(top_titles)
        text_batch.append(top_texts)
        doc_ids_batch.append(top_doc_ids)

    if do_dump and records:
        append_candidate_dump_jsonl(dump_candidates_path, records)

    timing_stats = {
        "bm25_time": bm25_time,
        "e5_rerank_time": e5_rerank_time,
    }
    return title_batch, text_batch, doc_ids_batch, timing_stats


def main_batch(
    task_contents,
    question_type,
    ids,
    batch_gold_answers,
    gold_retrieved_docs,
    checkpoint_file,
    max_turns,
    dataset_name,
    gpt,
    top_docs,
    remove_repeat_docs,
    batch_questions=None,
    write_csv=True,
    bm25_top_k=50,
    use_e5_rerank=False,
    scoring_mode="e5_only",
    alpha=0.5,
    rrf_k=60,
    e5_query_mode="q1_sym",
    use_kirag_format=True,
    skip_rerank_turn0=False,
    dump_candidates_path=None,
    reranker=None,
    timing_accumulator=None,
):
    """Run one batched multi-turn RAG loop."""
    if batch_questions is None:
        batch_questions = [""] * len(task_contents)

    turn = 0
    results = []
    all_past_titles = [[] for _ in task_contents]
    all_past_doc_ids = [[] for _ in task_contents]
    evidence_context_so_far = [""] * len(task_contents)
    raw_retrieved_concat_so_far = [""] * len(task_contents)

    while turn <= max_turns and task_contents:
        verdicts, missing_facts_list = call_suff_gate_batch(
            batch_questions,
            evidence_context_so_far,
            gate_model,
            gate_tokenizer,
        )

        for i, verdict in enumerate(verdicts):
            if should_force_first_retrieval(turn, evidence_context_so_far[i], verdict):
                verdicts[i] = False
                missing_facts_list[i] = []

        done_idx = [i for i, verdict in enumerate(verdicts) if verdict or turn == max_turns]
        need_retrieve_idx = [i for i, verdict in enumerate(verdicts) if (not verdict) and turn < max_turns]

        if need_retrieve_idx:
            sub_queries = [
                build_query_from_missing(
                    batch_questions[i],
                    missing_facts_list[i],
                    dataset_name=dataset_name,
                )
                for i in need_retrieve_idx
            ]
            sub_past_doc_ids = [all_past_doc_ids[i] for i in need_retrieve_idx]
            sub_questions = [batch_questions[i] for i in need_retrieve_idx]
            sub_missing_facts = [missing_facts_list[i] for i in need_retrieve_idx]
            sub_ids = [ids[i] for i in need_retrieve_idx]
            sub_gold_docs = [gold_retrieved_docs[i] for i in need_retrieve_idx]

            sub_titles, sub_texts, sub_doc_ids, turn_timing = hybrid_search_batch(
                bm25_queries=sub_queries,
                questions=sub_questions,
                missing_facts_batch=sub_missing_facts,
                all_past_doc_ids=sub_past_doc_ids,
                turn=turn,
                dataset_name=dataset_name,
                k=top_docs,
                bm25_top_k=bm25_top_k,
                remove_repeat_docs=remove_repeat_docs,
                use_e5_rerank=use_e5_rerank,
                reranker=reranker,
                scoring_mode=scoring_mode,
                alpha=alpha,
                rrf_k=rrf_k,
                e5_query_mode=e5_query_mode,
                use_kirag_format=use_kirag_format,
                skip_rerank_turn0=skip_rerank_turn0,
                dump_candidates_path=dump_candidates_path,
                ids=sub_ids,
                gold_docs_batch=sub_gold_docs,
            )

            if timing_accumulator is not None:
                timing_accumulator["bm25_time"] = (
                    timing_accumulator.get("bm25_time", 0.0) + turn_timing["bm25_time"]
                )
                timing_accumulator["e5_rerank_time"] = (
                    timing_accumulator.get("e5_rerank_time", 0.0) + turn_timing["e5_rerank_time"]
                )

            for local_index, global_index in enumerate(need_retrieve_idx):
                for doc_id, title in zip(sub_doc_ids[local_index], sub_titles[local_index]):
                    if doc_id and doc_id != "No results found." and doc_id not in all_past_doc_ids[global_index]:
                        all_past_doc_ids[global_index].append(doc_id)
                    if title and title != "No results found." and title not in all_past_titles[global_index]:
                        all_past_titles[global_index].append(title)

                new_raw = concat_raw_retrieved_docs(sub_titles[local_index], sub_texts[local_index])
                if not new_raw:
                    continue
                if raw_retrieved_concat_so_far[global_index]:
                    raw_retrieved_concat_so_far[global_index] += "\n\n---\n\n" + new_raw
                else:
                    raw_retrieved_concat_so_far[global_index] = new_raw

            sub_evidence_ids = concat_and_pick_sentences_batch(
                questions=sub_questions,
                titles_batch=sub_titles,
                texts_batch=sub_texts,
                missing_facts_batch=sub_missing_facts,
                dataset_name=dataset_name,
                gpt=gpt,
                return_top_k=6,
                max_sents_per_doc=40,
            )

            for local_index, global_index in enumerate(need_retrieve_idx):
                merged = merge_evidence_only(
                    sub_titles[local_index],
                    sub_texts[local_index],
                    sub_evidence_ids[local_index],
                )
                evidence_context_so_far[global_index] = append_evidence_context(
                    evidence_context_so_far[global_index],
                    merged,
                )
                task_contents[global_index] = update_task_with_evidence(
                    task_contents[global_index],
                    sub_queries[local_index],
                    merged,
                )

        predicted_answers = {}
        correct_answer_flags = {}

        if done_idx:
            done_tasks = [task_contents[i] for i in done_idx]

            done_outputs = call_reasoner_batch(
                system_prefixes=get_answer_system_prompt(dataset_name),
                task_contents=done_tasks,
                gpt=gpt,
                temperature=0.0,
                top_p=1.0,
                max_new_tokens=128,
                do_sample=False,
            )

            for local_index, global_index in enumerate(done_idx):
                pred_answer, _ = extract_final_answer_and_rationale(
                    done_outputs[local_index],
                    question_type,
                )
                pred_answer_norm = normalize_answer(pred_answer)
                predicted_answers[global_index] = pred_answer_norm
                correct_answer_flags[global_index] = bool(
                    exact_match_multiple(pred_answer_norm, batch_gold_answers[global_index])
                )

        for i in range(len(task_contents)):
            unique_titles = list(dict.fromkeys(all_past_titles[i]))
            correct_retrieval = all(
                exact_match_multiple(gold_title, unique_titles)
                for gold_title in gold_retrieved_docs[i]
            )

            pred_answer_norm = predicted_answers.get(i, "")
            correct_answer = correct_answer_flags.get(i, False) if pred_answer_norm else False

            results.append(
                {
                    "ID": ids[i],
                    "Turn": turn + 1,
                    "Reasoner Task Content": task_contents[i],
                    "Evidence Context So Far": evidence_context_so_far[i],
                    "Raw Retrieved Docs": raw_retrieved_concat_so_far[i],
                    "Gate Output": bool(verdicts[i]),
                    "SuffMissingFacts": missing_facts_list[i],
                    "Reasoner Answer": pred_answer_norm,
                    "Gold Answer": batch_gold_answers[i],
                    "Correct Answer": correct_answer,
                    "Gold Retrieved Docs": gold_retrieved_docs[i],
                    "Retrieved Titles So Far": unique_titles,
                    "Correct Retrieval": correct_retrieval,
                }
            )

        if not need_retrieve_idx:
            break

        task_contents = [task_contents[i] for i in need_retrieve_idx]
        ids = [ids[i] for i in need_retrieve_idx]
        batch_gold_answers = [batch_gold_answers[i] for i in need_retrieve_idx]
        gold_retrieved_docs = [gold_retrieved_docs[i] for i in need_retrieve_idx]
        batch_questions = [batch_questions[i] for i in need_retrieve_idx]
        all_past_titles = [all_past_titles[i] for i in need_retrieve_idx]
        all_past_doc_ids = [all_past_doc_ids[i] for i in need_retrieve_idx]
        evidence_context_so_far = [evidence_context_so_far[i] for i in need_retrieve_idx]
        raw_retrieved_concat_so_far = [raw_retrieved_concat_so_far[i] for i in need_retrieve_idx]
        turn += 1

    if write_csv and checkpoint_file:
        save_results_to_csv(pd.DataFrame(results, columns=CSV_COLUMNS), checkpoint_file)

    return results


def load_corpus_and_searcher(dataset_name):
    """Load corpus, retriever settings, and initialize the searcher."""
    #leazy import to test the module with pytest
    from pyserini.search.lucene import LuceneSearcher as SimpleSearcher

    corpus_path, settings_path = get_bm25_resource_paths(dataset_name)

    with open(corpus_path, "rb") as f:
        loaded_corpus = pickle.load(f)
    with open(settings_path, "rb") as f:
        settings = pickle.load(f)

    searcher_obj = SimpleSearcher(settings["index_dir"])
    searcher_obj.set_bm25(settings.get("k1", 0.9), settings.get("b", 0.4))
    return loaded_corpus, searcher_obj


def load_reasoner_and_gate(args):
    """Load the main reasoner and the sufficiency gate (4-bit by default, fp16 with --no_4bit)."""
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    global MODEL

    compute_dtype = torch.float16
    use_4bit = not getattr(args, "no_4bit", False)
    precision_label = "4-bit" if use_4bit else "fp16"

    load_kwargs = {
        "torch_dtype": compute_dtype,
        "low_cpu_mem_usage": True,
        "device_map": "auto",
    }
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    if args.gpt:
        if not os.getenv("CHATANYWHERE_API_KEY"):
            raise ValueError("CHATANYWHERE_API_KEY not set.")

        MODEL = "gpt-4o-mini"
        loaded_tokenizer = None
        loaded_model = None
    else:
        model_id = os.getenv("LLAMA_PATH")
        if not model_id:
            raise ValueError("LLAMA_PATH not set.")

        loaded_tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            padding_side="left",
        )

        if loaded_tokenizer.pad_token is None:
            loaded_tokenizer.pad_token = loaded_tokenizer.eos_token

        print(f"[INFO] Loading {precision_label} Answer Reasoner...")

        loaded_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            **load_kwargs,
        )

        loaded_model.config.pad_token_id = loaded_tokenizer.pad_token_id

    suff_base_path = os.getenv("SUFF_BASE_PATH")
    if not suff_base_path:
        raise ValueError("SUFF_BASE_PATH not set.")

    loaded_gate_tokenizer = AutoTokenizer.from_pretrained(
        suff_base_path,
        padding_side="left",
        use_fast=False,
    )

    if loaded_gate_tokenizer.pad_token is None:
        loaded_gate_tokenizer.pad_token = loaded_gate_tokenizer.eos_token

    print(f"[INFO] Loading {precision_label} S2G-Judge...")

    gate_base_model = AutoModelForCausalLM.from_pretrained(
        suff_base_path,
        **load_kwargs,
    )

    suff_lora_path = os.getenv("SUFF_LORA_PATH")
    if not suff_lora_path:
        raise ValueError("SUFF_LORA_PATH not set.")

    print(f"[INFO] Loading sufficiency LoRA from {suff_lora_path}")

    loaded_gate_model = PeftModel.from_pretrained(
        gate_base_model,
        suff_lora_path,
        is_trainable=False,
    )

    loaded_gate_model.config.pad_token_id = loaded_gate_tokenizer.pad_token_id

    if args.gpt:
        loaded_gate_model = accelerator.prepare(loaded_gate_model)
    else:
        loaded_model.eval()

    loaded_gate_model.eval()

    return (
        loaded_tokenizer,
        loaded_model,
        loaded_gate_tokenizer,
        loaded_gate_model,
    )


def run_system(
    input_file,
    output_file,
    question_type,
    log_file,
    dataset_name,
    batch_size=8,
    max_turns=4,
    gpt=False,
    top_docs=6,
    remove_repeat_docs=False,
    start_index=0,
    end_index=5000,
    resume=False,
    bm25_top_k=50,
    use_e5_rerank=False,
    scoring_mode="e5_only",
    alpha=0.5,
    rrf_k=60,
    e5_query_mode="q1_sym",
    use_kirag_format=True,
    skip_rerank_turn0=False,
    dump_candidates_path=None,
    reranker=None,
):
    """Run the end-to-end evaluation loop with optional resume and hybrid timing/VRAM stats."""
    data = pd.read_csv(input_file)
    total_rows = len(data)
    start = max(0, int(start_index or 0))
    end = total_rows if end_index is None else min(total_rows, int(end_index))

    if start >= end:
        print(f"[Subset] Empty slice: start={start}, end={end}, total={total_rows}")
        return

    data = data.iloc[start:end].reset_index(drop=True)
    print(f"[Subset] Using rows [{start}, {end}) -> {len(data)} rows")

    if resume and os.path.exists(output_file):
        existing_df = pd.read_csv(output_file)
        if "ID" in existing_df.columns and len(existing_df) > 0:
            completed_ids = set(existing_df["ID"].astype(str))
            before_count = len(data)
            data = data[~data["ID"].astype(str).isin(completed_ids)].reset_index(drop=True)
            print(
                f"[Resume] Skipped {before_count - len(data)} completed questions "
                f"from {output_file}; remaining: {len(data)}"
            )

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    run_start = time.perf_counter()
    timing_accumulator = {"bm25_time": 0.0, "e5_rerank_time": 0.0}

    for offset in range(0, len(data), batch_size):
        batch = data.iloc[offset : offset + batch_size]

        batch_ids = [row["ID"] for _, row in batch.iterrows()]
        batch_questions = [row["Question"] for _, row in batch.iterrows()]
        batch_gold_answers = [_load_gold_answers(row) for _, row in batch.iterrows()]
        batch_gold_docs = [_load_gold_documents(row) for _, row in batch.iterrows()]

        task_contents = [
            f"Question: {question}\n" if gpt else f"Question: {question}\nContext:\n"
            for question in batch_questions
        ]

        batch_results = main_batch(
            task_contents=task_contents,
            question_type=question_type,
            ids=batch_ids,
            batch_gold_answers=batch_gold_answers,
            gold_retrieved_docs=batch_gold_docs,
            checkpoint_file=output_file,
            max_turns=max_turns,
            dataset_name=dataset_name,
            gpt=gpt,
            top_docs=top_docs,
            remove_repeat_docs=remove_repeat_docs,
            batch_questions=batch_questions,
            write_csv=False,
            bm25_top_k=bm25_top_k,
            use_e5_rerank=use_e5_rerank,
            scoring_mode=scoring_mode,
            alpha=alpha,
            rrf_k=rrf_k,
            e5_query_mode=e5_query_mode,
            use_kirag_format=use_kirag_format,
            skip_rerank_turn0=skip_rerank_turn0,
            dump_candidates_path=dump_candidates_path,
            reranker=reranker,
            timing_accumulator=timing_accumulator,
        )

        if batch_results:
            save_results_to_csv(pd.DataFrame(batch_results, columns=CSV_COLUMNS), output_file)

    total_time = time.perf_counter() - run_start

    if os.path.exists(output_file):
        df = pd.read_csv(output_file)
    else:
        df = pd.DataFrame(columns=CSV_COLUMNS)

    if len(df):
        df_sorted = df.sort_values(["ID", "Turn"])
        df_final = df_sorted.groupby("ID", as_index=False).tail(1)
    else:
        df_final = pd.DataFrame(columns=CSV_COLUMNS)

    acc = float(df_final["Correct Answer"].mean()) if len(df_final) else 0.0
    ret = float(df_final["Correct Retrieval"].mean()) if len(df_final) else 0.0
    avg_turn = float(df_final["Turn"].mean()) if len(df_final) else 0.0

    active_reranker = reranker if reranker is not None else e5_reranker
    cache_stats = None
    if active_reranker is not None:
        if callable(getattr(active_reranker, "get_cache_stats", None)):
            cache_stats = active_reranker.get_cache_stats()
        elif hasattr(active_reranker, "cache_hits") and hasattr(active_reranker, "cache_misses"):
            cache_stats = {
                "enabled": getattr(active_reranker, "enable_cache", None),
                "hits": active_reranker.cache_hits,
                "misses": active_reranker.cache_misses,
                "size": len(getattr(active_reranker, "_doc_cache", {})),
            }

    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n===== Final Evaluation =====\n")
        f.write(f"Num rows (all turns): {len(df)}\n")
        f.write(f"Num questions (final rows): {len(df_final)}\n")
        f.write(f"Batch Size: {batch_size}\n")
        f.write(f"Correct Answer (mean): {acc:.4f}\n")
        f.write(f"Correct Retrieval (mean): {ret:.4f}\n")
        f.write(f"Average Turn: {avg_turn:.2f}\n")
        f.write("--- Hybrid Retrieval & Runtime ---\n")
        f.write(f"Use E5 Rerank: {bool(use_e5_rerank)}\n")
        f.write(f"BM25 Top-K: {bm25_top_k} | Final Top-Docs: {top_docs}\n")
        f.write(f"Scoring Mode: {scoring_mode} | Alpha: {alpha} | RRF-K: {rrf_k}\n")
        f.write(
            f"E5 Query Mode: {e5_query_mode} | KiRAG Format: {bool(use_kirag_format)} | "
            f"Skip Rerank Turn 0: {bool(skip_rerank_turn0)}\n"
        )
        f.write(f"Dump Candidates Path: {dump_candidates_path}\n")
        f.write(f"Total Time (s): {total_time:.2f}\n")
        f.write(f"BM25 Time (s): {timing_accumulator['bm25_time']:.2f}\n")
        f.write(f"E5 Rerank Time (s): {timing_accumulator['e5_rerank_time']:.2f}\n")
        if cache_stats is not None:
            f.write(f"E5 Cache Stats: {cache_stats}\n")
        if torch.cuda.is_available():
            peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
            f.write(
                f"CUDA Peak Memory (MB) - Allocated: {peak_alloc_mb:.1f} | "
                f"Reserved: {peak_reserved_mb:.1f}\n"
            )
        f.write("============================================\n")

    print("Generation complete.")


def main():
    global accelerator, tokenizer, model, gate_tokenizer, gate_model, searcher, corpus, e5_reranker

    args = parse_args()

    if args.input_path is None:
        args.input_path = f"data/original/{args.experiment_name}_dev.csv"
    if args.output_path is None:
        args.output_path = f"predictions/{args.experiment_name}_predictions.csv"
    if args.log_path is None:
        args.log_path = f"logs/{args.experiment_name}_log.txt"

    args.dataset_name = infer_dataset_name(
        dataset_name=args.dataset_name,
        input_path=args.input_path,
        experiment_name=args.experiment_name,
    )

    accelerator = Accelerator()
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    corpus, searcher = load_corpus_and_searcher(args.dataset_name)
    tokenizer, model, gate_tokenizer, gate_model = load_reasoner_and_gate(args)

    if args.use_e5_rerank:
        print(f"[INFO] Loading E5 reranker: {args.e5_model}")
        e5_reranker = E5Reranker(
            model_name=args.e5_model,
            device=args.e5_device,
            batch_size=args.e5_batch_size,
            max_length=args.e5_max_length,
            use_fp16=not args.no_e5_fp16,
            enable_cache=not args.no_e5_cache,
        )
    else:
        e5_reranker = None

    run_system(
        input_file=args.input_path,
        output_file=args.output_path,
        question_type=args.question_type,
        log_file=args.log_path,
        dataset_name=args.dataset_name,
        batch_size=args.batch_size,
        max_turns=args.max_turns,
        gpt=args.gpt,
        top_docs=args.top_docs,
        remove_repeat_docs=args.remove_repeat_docs,
        start_index=args.start_index,
        end_index=args.end_index,
        resume=args.resume,
        bm25_top_k=args.bm25_top_k,
        use_e5_rerank=args.use_e5_rerank,
        scoring_mode=args.scoring_mode,
        alpha=args.alpha,
        rrf_k=args.rrf_k,
        e5_query_mode=args.e5_query_mode,
        use_kirag_format=not args.no_kirag_format,
        skip_rerank_turn0=args.skip_rerank_turn0,
        dump_candidates_path=args.dump_candidates_path,
        reranker=e5_reranker,
    )


if __name__ == "__main__":
    main()