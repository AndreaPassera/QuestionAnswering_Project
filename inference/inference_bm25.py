# -*- coding: utf-8 -*-
import argparse
import json
import os
import pickle
import re
import sys
import time

import pandas as pd
import torch
from accelerate import Accelerator
from openai import OpenAI
from pyserini.search.lucene import LuceneSearcher as SimpleSearcher

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.evaluation import exact_match_multiple, normalize_answer
from utils.prompt_template import force_answer_prompt, TRIVIAQA_SELECTOR_SYSTEM_PROMPT, TRIVIAQA_FORCE_ANSWER_PROMPT, SELECTOR_SYSTEM_PROMPT, SUFF_SYSTEM_PROMPT
from utils.text_processing import (
    extract_evidence_global_ids,
    extract_final_answer_and_rationale,
    extract_gap_items,
    safe_literal_eval,
)
from utils.corpus_selection import get_bm25_resource_paths, infer_dataset_name
from utils.corpus_store import SQLiteCorpus
from utils.multiquery_rrf import (
    bm25_multiquery_rrf_search_batch,
    build_queries_batch,
    build_queries_batch_v2,
)
from utils.sbert_sentence_filter import (
    DEFAULT_SBERT_MODEL,
    filter_and_order_sentences_sbert,
    get_sbert_encoder,
)

try:
    from tqdm import tqdm as _tqdm
except Exception:
    _tqdm = None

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
    "Retrieval Queries",
]

MQ_VERSION_ALIASES = {
    "unweighted": "unweighted",
    "anchor_weighted": "anchor_weighted",
    "consensus_gated": "consensus_gated",
    "v1": "unweighted",
    "v2": "anchor_weighted",
    "v3": "consensus_gated",
}

MQ_VERSION_DEFAULTS = {
    "unweighted": {"max_queries": 4, "rrf_k": 60, "rrf_candidate_k": 50, "rrf_anchor_weight": 1.0, "rrf_anchor_protect": 0},
    "anchor_weighted": {"max_queries": 4, "rrf_k": 10, "rrf_candidate_k": 20, "rrf_anchor_weight": 2.0, "rrf_anchor_protect": 0},
    "consensus_gated": {"max_queries": 4, "rrf_k": 10, "rrf_candidate_k": 20, "rrf_anchor_weight": 2.0, "rrf_anchor_protect": 5},
}

accelerator = None
tokenizer = None
model = None
gate_tokenizer = None
gate_model = None
searcher = None
corpus = None
MODEL = None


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
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("CHATANYWHERE_API_KEY")
        if not api_key:
            raise RuntimeError("Please set OPENAI_API_KEY.")

        client = OpenAI(
            base_url=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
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
    model_device = getattr(model, "device", accelerator.device)
    inputs = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(model_device)

    gen_kwargs = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "max_new_tokens": max_new_tokens,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.no_grad():
        generated = model.generate(**gen_kwargs)

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = generated[:, prompt_len:]
    decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    return [text.strip() for text in decoded]


def bm25_search_batch(query_texts, all_past_doc_ids, k=2, remove_repeat_docs=True):
    """Run BM25 search with optional exact-doc de-duplication."""
    past_doc_id_sets = [set(x) for x in all_past_doc_ids] if remove_repeat_docs else [set() for _ in all_past_doc_ids]

    titles_batch = []
    texts_batch = []
    doc_ids_batch = []

    for query_index, query_text in enumerate(query_texts):
        hits = searcher.search(str(query_text or "").strip(), k=max(k, 50))
        filtered_doc_ids = []
        for hit in hits:
            doc_id = hit.docid
            if doc_id not in corpus:
                continue
            if remove_repeat_docs and doc_id in past_doc_id_sets[query_index]:
                continue
            filtered_doc_ids.append(doc_id)
            if len(filtered_doc_ids) >= k:
                break

        top_titles = []
        top_texts = []
        top_doc_ids = []
        for doc_id in filtered_doc_ids:
            top_doc_ids.append(doc_id)
            top_titles.append(corpus[doc_id].get("title", "No results found."))
            top_texts.append(corpus[doc_id].get("text", "No results found."))

        if not top_titles:
            top_doc_ids = [""]
            top_titles = ["No results found."]
            top_texts = ["No results found."]

        titles_batch.append(top_titles)
        texts_batch.append(top_texts)
        doc_ids_batch.append(top_doc_ids)

    return titles_batch, texts_batch, doc_ids_batch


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
    gate_device = getattr(gate_model_obj, "device", accelerator.device)
    inputs = gate_tokenizer_obj(
        prompts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(gate_device)

    with torch.no_grad():
        outputs = gate_model_obj.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            pad_token_id=gate_tokenizer_obj.pad_token_id,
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
    use_sbert_sent_filter=False,
    sbert_model=DEFAULT_SBERT_MODEL,
    sbert_top_sentences=36,
    sbert_order="doc_max",
    sbert_min_per_doc=1,
    timing_stats=None,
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

        if use_sbert_sent_filter:
            t_sbert_start = time.perf_counter()
            sentences = filter_and_order_sentences_sbert(
                question=question,
                missing_facts=missing_facts,
                sentences=sentences,
                top_k=sbert_top_sentences,
                min_per_doc=sbert_min_per_doc,
                order=sbert_order,
                model_name=sbert_model,
                include_title=True,
            )
            if timing_stats is not None:
                timing_stats["sbert_filter_seconds"] = (
                    timing_stats.get("sbert_filter_seconds", 0.0)
                    + (time.perf_counter() - t_sbert_start)
                )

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
    """Append results to CSV with a stable column order (aligned to an existing file's header)."""
    if not os.path.isfile(filename):
        df.reindex(columns=CSV_COLUMNS).to_csv(filename, index=False)
        return

    try:
        existing_columns = list(pd.read_csv(filename, nrows=0).columns)
    except Exception:
        existing_columns = CSV_COLUMNS
    df.reindex(columns=existing_columns).to_csv(filename, mode="a", header=False, index=False)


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
    timing_stats=None,
    use_multiquery_rrf=False,
    multiquery_mode="structured",
    max_queries=4,
    rrf_k=60,
    rrf_candidate_k=50,
    mq_version="v1",
    rrf_anchor_weight=1.0,
    rrf_anchor_protect=0,
    mq_gap_only=False,
    rrf_title_rescore=False,
    mq_abbrev_expand=False,
    use_sbert_sent_filter=False,
    sbert_model=DEFAULT_SBERT_MODEL,
    sbert_top_sentences=36,
    sbert_order="doc_max",
    sbert_min_per_doc=1,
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

        turn_queries = {}

        if need_retrieve_idx:
            n_need = len(need_retrieve_idx)
            sub_titles = [None] * n_need
            sub_texts = [None] * n_need
            sub_doc_ids = [None] * n_need
            sub_queries = [None] * n_need

            if use_multiquery_rrf:
                mq_local_pos = [
                    lp
                    for lp, gi in enumerate(need_retrieve_idx)
                    if (not mq_gap_only) or (turn > 0 and bool(missing_facts_list[gi]))
                ]
            else:
                mq_local_pos = []

            mq_local_set = set(mq_local_pos)
            base_local_pos = [lp for lp in range(n_need) if lp not in mq_local_set]

            q_elapsed = 0.0
            ret_elapsed = 0.0
            num_queries_exec = 0

            if base_local_pos:
                t_q_start = time.perf_counter()
                base_queries = [
                    build_query_from_missing(
                        batch_questions[need_retrieve_idx[lp]],
                        missing_facts_list[need_retrieve_idx[lp]],
                        dataset_name=dataset_name,
                    )
                    for lp in base_local_pos
                ]
                q_elapsed += time.perf_counter() - t_q_start

                base_past_ids = [all_past_doc_ids[need_retrieve_idx[lp]] for lp in base_local_pos]
                t_ret_start = time.perf_counter()
                b_titles, b_texts, b_doc_ids = bm25_search_batch(
                    base_queries,
                    base_past_ids,
                    k=top_docs,
                    remove_repeat_docs=remove_repeat_docs,
                )
                ret_elapsed += time.perf_counter() - t_ret_start
                num_queries_exec += len(base_queries)

                for idx_b, lp in enumerate(base_local_pos):
                    gi = need_retrieve_idx[lp]
                    sub_titles[lp] = b_titles[idx_b]
                    sub_texts[lp] = b_texts[idx_b]
                    sub_doc_ids[lp] = b_doc_ids[idx_b]
                    sub_queries[lp] = base_queries[idx_b]
                    turn_queries[gi] = [base_queries[idx_b]]

            if mq_local_pos:
                t_q_start = time.perf_counter()
                mq_questions = [batch_questions[need_retrieve_idx[lp]] for lp in mq_local_pos]
                mq_missing = [missing_facts_list[need_retrieve_idx[lp]] for lp in mq_local_pos]
                mq_evidences = [evidence_context_so_far[need_retrieve_idx[lp]] for lp in mq_local_pos]
                canonical_mq = MQ_VERSION_ALIASES.get(mq_version, mq_version)
                is_v2_plus = canonical_mq in ("anchor_weighted", "consensus_gated")
                is_v3 = canonical_mq == "consensus_gated"
                mq_trusted_masks = None
                if is_v2_plus:
                    if is_v3:
                        mq_query_lists, mq_query_weights, mq_trusted_masks = build_queries_batch_v2(
                            questions=mq_questions,
                            missing_facts_batch=mq_missing,
                            mode=multiquery_mode,
                            max_queries=max_queries,
                            dataset_name=dataset_name,
                            call_reasoner_fn=call_reasoner_batch,
                            gpt=gpt,
                            anchor_weight=rrf_anchor_weight,
                            return_trusted_mask=True,
                            abbrev_expand=mq_abbrev_expand,
                            evidence_contexts_batch=mq_evidences,
                        )
                    else:
                        mq_query_lists, mq_query_weights = build_queries_batch_v2(
                            questions=mq_questions,
                            missing_facts_batch=mq_missing,
                            mode=multiquery_mode,
                            max_queries=max_queries,
                            dataset_name=dataset_name,
                            call_reasoner_fn=call_reasoner_batch,
                            gpt=gpt,
                            anchor_weight=rrf_anchor_weight,
                            abbrev_expand=mq_abbrev_expand,
                            evidence_contexts_batch=mq_evidences,
                        )
                else:
                    mq_query_lists = build_queries_batch(
                        questions=mq_questions,
                        missing_facts_batch=mq_missing,
                        mode=multiquery_mode,
                        max_queries=max_queries,
                        dataset_name=dataset_name,
                        call_reasoner_fn=call_reasoner_batch,
                        gpt=gpt,
                    )
                    mq_query_weights = None
                q_elapsed += time.perf_counter() - t_q_start

                mq_past_ids = [all_past_doc_ids[need_retrieve_idx[lp]] for lp in mq_local_pos]
                t_ret_start = time.perf_counter()
                m_titles, m_texts, m_doc_ids = bm25_multiquery_rrf_search_batch(
                    searcher=searcher,
                    corpus=corpus,
                    query_lists_batch=mq_query_lists,
                    all_past_doc_ids=mq_past_ids,
                    k=top_docs,
                    remove_repeat_docs=remove_repeat_docs,
                    rrf_k=rrf_k,
                    rrf_candidate_k=rrf_candidate_k,
                    query_weights_batch=mq_query_weights,
                    anchor_protect=rrf_anchor_protect if is_v2_plus else 0,
                    filter_aware_depth=is_v2_plus,
                    require_consensus_or_trusted_rank1=is_v3,
                    trusted_rank1_mask_batch=mq_trusted_masks,
                    rescued_insert_pos=1 if is_v3 else None,
                    title_rescore=rrf_title_rescore,
                    questions_batch=mq_questions,
                    missing_facts_batch=mq_missing,
                )
                ret_elapsed += time.perf_counter() - t_ret_start
                num_queries_exec += sum(len(q_list) for q_list in mq_query_lists)

                for idx_m, lp in enumerate(mq_local_pos):
                    gi = need_retrieve_idx[lp]
                    q_list = mq_query_lists[idx_m]
                    sub_titles[lp] = m_titles[idx_m]
                    sub_texts[lp] = m_texts[idx_m]
                    sub_doc_ids[lp] = m_doc_ids[idx_m]
                    sub_queries[lp] = q_list[0] if q_list else batch_questions[gi]
                    turn_queries[gi] = list(q_list)

            if timing_stats is not None:
                timing_stats["query_gen_seconds"] += q_elapsed
                timing_stats["retrieval_seconds"] += ret_elapsed
                timing_stats["retrieval_question_turns"] += len(need_retrieve_idx)
                timing_stats["total_queries_executed"] += num_queries_exec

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
                questions=[batch_questions[i] for i in need_retrieve_idx],
                titles_batch=sub_titles,
                texts_batch=sub_texts,
                missing_facts_batch=[missing_facts_list[i] for i in need_retrieve_idx],
                dataset_name=dataset_name,
                gpt=gpt,
                return_top_k=6,
                max_sents_per_doc=40,
                use_sbert_sent_filter=use_sbert_sent_filter,
                sbert_model=sbert_model,
                sbert_top_sentences=sbert_top_sentences,
                sbert_order=sbert_order,
                sbert_min_per_doc=sbert_min_per_doc,
                timing_stats=timing_stats,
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
                    "Retrieval Queries": json.dumps(turn_queries.get(i, []), ensure_ascii=False),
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
    backup_output_path=None,
    use_multiquery_rrf=False,
    multiquery_mode="structured",
    max_queries=4,
    rrf_k=60,
    rrf_candidate_k=50,
    mq_version="v1",
    rrf_anchor_weight=1.0,
    rrf_anchor_protect=0,
    mq_gap_only=False,
    rrf_title_rescore=False,
    mq_abbrev_expand=False,
    use_sbert_sent_filter=False,
    sbert_model=DEFAULT_SBERT_MODEL,
    sbert_top_sentences=36,
    sbert_order="doc_max",
    sbert_min_per_doc=1,
):
    """Run the end-to-end evaluation loop."""
    data = pd.read_csv(input_file)
    total_rows = len(data)
    start = max(0, int(start_index or 0))
    end = total_rows if end_index is None else min(total_rows, int(end_index))

    if start >= end:
        print(f"[Subset] Empty slice: start={start}, end={end}, total={total_rows}")
        return

    data = data.iloc[start:end].reset_index(drop=True)
    print(f"[Subset] Using rows [{start}, {end}) -> {len(data)} rows")

    if resume and output_file and os.path.exists(output_file):
        try:
            existing_df = pd.read_csv(output_file, usecols=["ID"])
            completed_ids = set(existing_df["ID"].astype(str).unique())
            before_n = len(data)
            data = data[~data["ID"].astype(str).isin(completed_ids)].reset_index(drop=True)
            print(
                f"[Resume] Skipping {before_n - len(data)} already-completed questions; "
                f"{len(data)} remaining."
            )
        except Exception as exc:
            print(f"[Resume] Warning: could not read existing {output_file} ({exc}); starting fresh.")

    timing_stats = {
        "query_gen_seconds": 0.0,
        "retrieval_seconds": 0.0,
        "sbert_filter_seconds": 0.0,
        "retrieval_question_turns": 0,
        "total_queries_executed": 0,
    }
    t_total_start = time.perf_counter()

    offsets = list(range(0, len(data), batch_size))
    batch_iter = (
        _tqdm(offsets, desc="S2G-RAG batches", unit="batch")
        if _tqdm is not None
        else offsets
    )

    for offset in batch_iter:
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
            timing_stats=timing_stats,
            use_multiquery_rrf=use_multiquery_rrf,
            multiquery_mode=multiquery_mode,
            max_queries=max_queries,
            rrf_k=rrf_k,
            rrf_candidate_k=rrf_candidate_k,
            mq_version=mq_version,
            rrf_anchor_weight=rrf_anchor_weight,
            rrf_anchor_protect=rrf_anchor_protect,
            mq_gap_only=mq_gap_only,
            rrf_title_rescore=rrf_title_rescore,
            mq_abbrev_expand=mq_abbrev_expand,
            use_sbert_sent_filter=use_sbert_sent_filter,
            sbert_model=sbert_model,
            sbert_top_sentences=sbert_top_sentences,
            sbert_order=sbert_order,
            sbert_min_per_doc=sbert_min_per_doc,
        )

        if batch_results:
            save_results_to_csv(pd.DataFrame(batch_results, columns=CSV_COLUMNS), output_file)
            if backup_output_path and os.path.exists(output_file):
                import shutil

                os.makedirs(os.path.dirname(backup_output_path) or ".", exist_ok=True)
                shutil.copy2(output_file, backup_output_path)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_elapsed = time.perf_counter() - t_total_start
    total_ret_pipeline_s = timing_stats["query_gen_seconds"] + timing_stats["retrieval_seconds"]
    q_turns = timing_stats["retrieval_question_turns"]
    avg_bm25_ms = (timing_stats["retrieval_seconds"] / q_turns) * 1000.0 if q_turns > 0 else 0.0
    avg_pipeline_ms = (total_ret_pipeline_s / q_turns) * 1000.0 if q_turns > 0 else 0.0
    avg_queries_per_turn = (
        timing_stats["total_queries_executed"] / q_turns if q_turns > 0 else 0.0
    )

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

    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n===== Final Evaluation =====\n")
        f.write(f"Num rows (all turns): {len(df)}\n")
        f.write(f"Num questions (final rows): {len(df_final)}\n")
        f.write(f"Batch Size: {batch_size}\n")
        f.write(f"MultiQuery RRF: {use_multiquery_rrf}\n")
        if use_multiquery_rrf:
            f.write(f"MultiQuery Version: {mq_version}\n")
            f.write(f"MultiQuery Mode: {multiquery_mode}\n")
            f.write(f"Max Queries: {max_queries}\n")
            f.write(f"RRF k: {rrf_k}\n")
            f.write(f"RRF Candidate k: {rrf_candidate_k}\n")
            f.write(f"RRF Anchor Weight: {rrf_anchor_weight}\n")
            f.write(f"RRF Anchor Protect: {rrf_anchor_protect}\n")
            f.write(f"MultiQuery Gap-Only (skip turn 0): {mq_gap_only}\n")
            f.write(f"RRF Title Rescore: {rrf_title_rescore}\n")
            f.write(f"MultiQuery Abbrev Expand: {mq_abbrev_expand}\n")
        f.write(f"SBERT Sentence Filter: {use_sbert_sent_filter}\n")
        if use_sbert_sent_filter:
            f.write(f"SBERT Model: {sbert_model}\n")
            f.write(f"SBERT Top Sentences: {sbert_top_sentences}\n")
            f.write(f"SBERT Order: {sbert_order}\n")
            f.write(f"SBERT Min Per Doc: {sbert_min_per_doc}\n")
        f.write(f"Correct Answer (mean): {acc:.4f}\n")
        f.write(f"Correct Retrieval (mean): {ret:.4f}\n")
        f.write(f"Average Turn: {avg_turn:.2f}\n")
        f.write(f"Total Inference Time (s): {total_elapsed:.2f}\n")
        f.write(f"Total Query-Gen Time (s): {timing_stats['query_gen_seconds']:.4f}\n")
        f.write(f"Total BM25/RRF Search Time (s): {timing_stats['retrieval_seconds']:.4f}\n")
        f.write(f"Total Retrieval Pipeline Time (s): {total_ret_pipeline_s:.4f}\n")
        if use_sbert_sent_filter:
            sbert_s = timing_stats.get("sbert_filter_seconds", 0.0)
            avg_sbert_ms = (sbert_s / q_turns) * 1000.0 if q_turns > 0 else 0.0
            f.write(f"Total SBERT Sentence-Filter Time (s): {sbert_s:.4f}\n")
            f.write(f"Avg SBERT Sentence-Filter Latency per Question-Turn (ms): {avg_sbert_ms:.2f}\n")
        f.write(f"Retrieval Question-Turns: {q_turns}\n")
        f.write(f"Avg Queries per Question-Turn: {avg_queries_per_turn:.2f}\n")
        f.write(f"Avg BM25/RRF Latency per Question-Turn (ms): {avg_bm25_ms:.2f}\n")
        f.write(f"Avg Retrieval Pipeline Latency per Question-Turn (ms): {avg_pipeline_ms:.2f}\n")
        f.write("============================================\n")

    print("Generation complete.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run multi-turn RAG with a sufficiency gate and evidence selector."
    )
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument(
        "--dataset_name",
        type=str,
        choices=["hotpotqa", "triviaqa", "2wikimultihopqa"],
        default=None,
    )
    parser.add_argument("--input_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--log_path", type=str, default=None)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument("--question_type", type=str, choices=["MCQ", "OEQ", "MATH"], default="OEQ")
    parser.add_argument("--gpt", action="store_true", default=False)
    parser.add_argument("--top_docs", type=int, default=6)
    parser.add_argument("--remove_repeat_docs", action="store_true", default=False)
    parser.add_argument(
        "--no_4bit",
        action="store_true",
        default=False,
        help="Disable default 4-bit NF4 quantization (use full FP16/BF16 on GPUs with >=24GB VRAM).",
    )
    parser.add_argument(
        "--reasoner_4bit",
        action="store_true",
        default=True,
        help="Load the local Reasoner/Selector LLM in 4-bit NF4 (enabled by default for Colab T4 compatibility).",
    )
    parser.add_argument(
        "--gate_4bit",
        action="store_true",
        default=True,
        help="Load the S2G-Judge base model in 4-bit NF4 (enabled by default for Colab T4 compatibility).",
    )
    parser.add_argument(
        "--use_sqlite_corpus",
        action="store_true",
        default=False,
        help="Force loading the SQLite corpus store instead of corpus.pkl to save CPU RAM.",
    )
    parser.add_argument(
        "--corpus_sqlite_path",
        type=str,
        default=None,
        help="Optional explicit path to a SQLite corpus database.",
    )
    parser.add_argument(
        "--index_dir",
        type=str,
        default=None,
        help="Optional explicit path to the Pyserini Lucene index directory.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Skip question IDs already present in --output_path and append remaining ones.",
    )
    parser.add_argument(
        "--backup_output_path",
        type=str,
        default=None,
        help="Optional mirror path (e.g. on Google Drive) updated after every completed batch.",
    )
    parser.add_argument(
        "--use_multiquery_rrf",
        action="store_true",
        default=False,
        help="Enable multi-query BM25 retrieval with Reciprocal Rank Fusion (RRF).",
    )
    parser.add_argument(
        "--multiquery_mode",
        type=str,
        choices=["structured", "llm", "hybrid", "dmqr"],
        default="structured",
        help="Auxiliary query generator: structured (rule-based), llm, hybrid, or dmqr (evidence-aware KWR/CCE/PAR).",
    )
    parser.add_argument(
        "--mq_version",
        type=str,
        choices=["unweighted", "anchor_weighted", "consensus_gated", "v1", "v2", "v3"],
        default="unweighted",
        help=(
            "Multi-query RRF strategy: "
            "unweighted (alias v1) = uniform RRF; "
            "anchor_weighted (alias v2) = anchor-weighted, entity-aware, noise-filtered RRF; "
            "consensus_gated (alias v3) = gap-only + selective consensus/trusted-rank1 gate (protect=5) + Doc #2 placement."
        ),
    )
    parser.add_argument(
        "--max_queries",
        type=int,
        default=None,
        help="Max queries per retrieval turn (including baseline anchor). Default: 4.",
    )
    parser.add_argument(
        "--rrf_k",
        type=int,
        default=None,
        help="Reciprocal Rank Fusion constant k. Default: 60 (unweighted) / 10 (anchor_weighted, consensus_gated).",
    )
    parser.add_argument(
        "--rrf_candidate_k",
        type=int,
        default=None,
        help="BM25 candidates per query before RRF. Default: 50 (unweighted) / 20 (anchor_weighted, consensus_gated).",
    )
    parser.add_argument(
        "--rrf_anchor_weight",
        type=float,
        default=None,
        help="RRF weight of query #0 (baseline anchor query). Default: 2.0.",
    )
    parser.add_argument(
        "--rrf_anchor_protect",
        type=int,
        default=None,
        help="Always keep top-N baseline anchor docs before RRF fills remaining slots. Default: 0 (anchor_weighted) / 5 (consensus_gated).",
    )
    parser.add_argument(
        "--mq_gap_only",
        action="store_true",
        default=False,
        help=(
            "Activate Multi-Query + RRF only on turn >= 1 when S2G-Judge has emitted non-empty gap items "
            "(uses baseline single-query retrieval on initial turn 0)."
        ),
    )
    parser.add_argument(
        "--rrf_title_rescore",
        action="store_true",
        default=False,
        help=(
            "Zero-reindex title-aware post-rescoring of RRF candidates "
            "(demotes Wikipedia disambiguation/list pages and boosts exact multi-token entity title matches)."
        ),
    )
    parser.add_argument(
        "--mq_abbrev_expand",
        action="store_true",
        default=False,
        help=(
            "Expand/contract common Wikipedia QA abbreviations (e.g. U.S. <-> United States, "
            "WWII <-> World War II) in structured and LLM auxiliary queries."
        ),
    )
    parser.add_argument(
        "--use_sbert_sent_filter",
        action="store_true",
        default=False,
        help=(
            "Enable Sentence-BERT (all-MiniLM-L6-v2) sentence-level semantic pre-ranking and filtering "
            "before the 4-bit LLM Sentence Selector."
        ),
    )
    parser.add_argument(
        "--sbert_model",
        type=str,
        default=DEFAULT_SBERT_MODEL,
        help=f"HuggingFace model ID for SBERT sentence filtering. Default: {DEFAULT_SBERT_MODEL}.",
    )
    parser.add_argument(
        "--sbert_top_sentences",
        type=int,
        default=36,
        help="Max candidate sentences passed to the LLM Sentence Selector after SBERT filtering. Default: 36.",
    )
    parser.add_argument(
        "--sbert_order",
        type=str,
        choices=["doc_max", "sentence"],
        default="doc_max",
        help=(
            "Ordering strategy for SBERT-filtered sentences: "
            "'doc_max' orders docs by best sentence cosine similarity while keeping intra-doc sentence order; "
            "'sentence' sorts all kept sentences globally by descending cosine similarity."
        ),
    )
    parser.add_argument(
        "--sbert_min_per_doc",
        type=int,
        default=1,
        help="Minimum highest-scoring sentences guaranteed per retrieved doc before global SBERT fill. Default: 1.",
    )
    args = parser.parse_args()

    args.mq_version = MQ_VERSION_ALIASES[args.mq_version]
    for key, value in MQ_VERSION_DEFAULTS[args.mq_version].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.mq_version == "consensus_gated":
        args.mq_gap_only = True
    return args


def _resolve_index_dir(settings, index_dir_override=None):
    """Resolve the Lucene index directory, handling moved/cached paths cleanly."""
    if index_dir_override:
        return index_dir_override

    saved_index_dir = settings.get("index_dir")
    if saved_index_dir and os.path.exists(saved_index_dir):
        return saved_index_dir

    if saved_index_dir:
        fallback = os.path.join("bm25_search", "pyserini_index", os.path.basename(saved_index_dir))
        if os.path.exists(fallback):
            return fallback

    return saved_index_dir


def load_corpus_and_searcher(dataset_name, use_sqlite_corpus=False, corpus_sqlite_path=None, index_dir=None):
    """Load corpus (pickle or low-RAM SQLite), retriever settings, and initialize the searcher."""
    corpus_path, settings_path = get_bm25_resource_paths(dataset_name)

    with open(settings_path, "rb") as f:
        settings = pickle.load(f)

    default_sqlite_path = os.path.splitext(corpus_path)[0] + ".sqlite"
    candidate_sqlite = corpus_sqlite_path or settings.get("corpus_sqlite") or default_sqlite_path
    if candidate_sqlite and not os.path.exists(candidate_sqlite) and os.path.exists(default_sqlite_path):
        candidate_sqlite = default_sqlite_path

    if use_sqlite_corpus or corpus_sqlite_path or (not os.path.exists(corpus_path) and os.path.exists(candidate_sqlite)):
        print(f"[INFO] Loading low-RAM SQLite corpus from {candidate_sqlite}")
        loaded_corpus = SQLiteCorpus(candidate_sqlite)
    else:
        with open(corpus_path, "rb") as f:
            loaded_corpus = pickle.load(f)

    resolved_index_dir = _resolve_index_dir(settings, index_dir_override=index_dir)
    searcher_obj = SimpleSearcher(resolved_index_dir)
    searcher_obj.set_bm25(settings.get("k1", 0.9), settings.get("b", 0.4))
    return loaded_corpus, searcher_obj


def _build_4bit_config(compute_dtype):
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def load_reasoner_and_gate(args):
    """Load the main reasoner and the sufficiency gate (4-bit NF4 by default for Colab compatibility)."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    global MODEL

    use_reasoner_4bit = bool(args.reasoner_4bit) and (not bool(args.no_4bit))
    use_gate_4bit = bool(args.gate_4bit) and (not bool(args.no_4bit))

    compute_dtype = (
        torch.bfloat16
        if (not use_reasoner_4bit and not use_gate_4bit and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    quantization_config = (
        _build_4bit_config(compute_dtype)
        if (use_reasoner_4bit or use_gate_4bit)
        else None
    )

    if args.gpt:
        if not (os.getenv("OPENAI_API_KEY") or os.getenv("CHATANYWHERE_API_KEY")):
            raise ValueError("OPENAI_API_KEY (or CHATANYWHERE_API_KEY) not set.")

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

        if use_reasoner_4bit:
            print(f"[INFO] Loading 4-bit Answer Reasoner from {model_id}...")
            loaded_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=quantization_config,
                torch_dtype=compute_dtype,
                low_cpu_mem_usage=True,
                device_map="auto",
            )
        else:
            loaded_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=compute_dtype,
                low_cpu_mem_usage=True,
                device_map="auto",
            )

        loaded_model.config.pad_token_id = loaded_tokenizer.pad_token_id

    suff_base_path = os.getenv("SUFF_BASE_PATH")
    if not suff_base_path:
        raise ValueError("SUFF_BASE_PATH not set.")

    try:
        loaded_gate_tokenizer = AutoTokenizer.from_pretrained(
            suff_base_path,
            padding_side="left",
            use_fast=True,
        )
    except Exception:
        loaded_gate_tokenizer = AutoTokenizer.from_pretrained(
            suff_base_path,
            padding_side="left",
            use_fast=False,
        )

    if loaded_gate_tokenizer.pad_token is None:
        loaded_gate_tokenizer.pad_token = loaded_gate_tokenizer.eos_token

    if use_gate_4bit:
        print(f"[INFO] Loading 4-bit S2G-Judge from {suff_base_path}...")
        gate_base_model = AutoModelForCausalLM.from_pretrained(
            suff_base_path,
            quantization_config=quantization_config,
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
    else:
        gate_base_model = AutoModelForCausalLM.from_pretrained(
            suff_base_path,
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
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

    if args.gpt or use_reasoner_4bit:
        if not use_gate_4bit:
            loaded_gate_model = accelerator.prepare(loaded_gate_model)
        if loaded_model is not None:
            loaded_model.eval()
    else:
        if use_gate_4bit:
            loaded_model = accelerator.prepare(loaded_model)
        else:
            loaded_model, loaded_gate_model = accelerator.prepare(loaded_model, loaded_gate_model)
        loaded_model.eval()

    if loaded_model is not None and getattr(loaded_model, "generation_config", None) is not None:
        loaded_model.generation_config.max_length = None
    if getattr(loaded_gate_model, "generation_config", None) is not None:
        loaded_gate_model.generation_config.max_length = None

    loaded_gate_model.eval()

    return (
        loaded_tokenizer,
        loaded_model,
        loaded_gate_tokenizer,
        loaded_gate_model,
    )


def main():
    global accelerator, tokenizer, model, gate_tokenizer, gate_model, searcher, corpus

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

    corpus, searcher = load_corpus_and_searcher(
        args.dataset_name,
        use_sqlite_corpus=args.use_sqlite_corpus,
        corpus_sqlite_path=args.corpus_sqlite_path,
        index_dir=args.index_dir,
    )
    tokenizer, model, gate_tokenizer, gate_model = load_reasoner_and_gate(args)
    if args.use_sbert_sent_filter:
        get_sbert_encoder(args.sbert_model)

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
        backup_output_path=args.backup_output_path,
        use_multiquery_rrf=args.use_multiquery_rrf,
        multiquery_mode=args.multiquery_mode,
        max_queries=args.max_queries,
        rrf_k=args.rrf_k,
        rrf_candidate_k=args.rrf_candidate_k,
        mq_version=args.mq_version,
        rrf_anchor_weight=args.rrf_anchor_weight,
        rrf_anchor_protect=args.rrf_anchor_protect,
        mq_gap_only=args.mq_gap_only,
        rrf_title_rescore=args.rrf_title_rescore,
        mq_abbrev_expand=args.mq_abbrev_expand,
        use_sbert_sent_filter=args.use_sbert_sent_filter,
        sbert_model=args.sbert_model,
        sbert_top_sentences=args.sbert_top_sentences,
        sbert_order=args.sbert_order,
        sbert_min_per_doc=args.sbert_min_per_doc,
    )


if __name__ == "__main__":
    main()
