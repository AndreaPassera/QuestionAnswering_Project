# -*- coding: utf-8 -*-
"""Multi-query BM25 retrieval with Reciprocal Rank Fusion (RRF) for S2G-RAG.

Query-generation modes:
- ``structured``: deterministic rule-based queries built from S2G-Judge gap items and
  question entities (no extra LLM calls).
- ``llm``: batched LLM query expansion targeting missing facts, with fallback to ``structured``.
- ``hybrid``: combines the baseline anchor, ``structured`` queries, and filtered ``llm`` queries.
- ``dmqr``: Evidence-Aware Diverse Multi-Query Rewriting (inspired by DMQR-RAG and Rewrite-Retrieve-Read)
  using adaptive few-shot selection over distinct information levels: Keyword/Bridge Resolution (KWR),
  Core Content Extraction (CCE), and Pseudo-Answer Expansion (PAR) grounded in accumulated evidence.

Fusion strategies (selectable via ``--mq_version``):
- ``unweighted`` (legacy alias ``v1``): uniform RRF (k=60, candidate_k=50) without anchor protection.
- ``anchor_weighted`` (legacy alias ``v2``): keeps the exact baseline query at index 0 with weight 2.0,
  uses k=10 / candidate_k=20, adds uncovered comparison-entity recovery, gap/description noise filtering,
  optional top-N anchor protection, and optional gap-only activation (skipping turn 0).
- ``consensus_gated`` (legacy alias ``v3``): gap-only mode with top-5 anchor protection; replaces at most
  one slot only when a candidate has multi-query consensus (>= 2 queries) or ranks #1 on a deterministic
  structured query, placing the admitted document at position #2.

Optional post-processing flags:
- ``title_rescore``: demotes Wikipedia disambiguation/list pages and boosts exact multi-token entity titles.
- ``abbrev_expand``: expands/contracts common abbreviations (e.g., U.S. <-> United States, WWII <-> World War II).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Callable, Sequence

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)
_NON_WORD_RE = re.compile(r"[^\w\s\-]+")
_QUESTION_STOPWORDS = {
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "where",
    "when",
    "why",
    "how",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "do",
    "does",
    "did",
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "from",
    "by",
    "with",
    "about",
    "as",
    "into",
    "that",
    "this",
    "these",
    "those",
    "it",
    "its",
    "both",
    "same",
    "and",
    "or",
}

MULTIQUERY_SYSTEM_PROMPT = """You are a search query generator for an iterative multi-hop Wikipedia QA system using BM25 retrieval.

Given an ORIGINAL QUESTION and MISSING FACTS (structured gap items), generate multiple concise, high-precision keyword search queries that target the missing information from complementary lexical angles (for example: entity + attribute, bridge entity title, alternative phrasing of the missing relation).

Rules:
- Focus queries on the missing facts rather than repeating filler words from the question.
- Keep each query short and BM25-friendly (typically 3 to 12 words).
- If there are multiple missing facts, dedicate separate queries to distinct missing facts so they do not dilute each other.
- Do not answer the question or invent unverified facts.

Output format (strict):
Return ONLY one JSON object and nothing else:
{"queries": ["query 1", "query 2", "query 3"]}
""".strip()


def _clean_whitespace(text: Any) -> str:
    return " ".join(str(text or "").strip().split())


def dedupe_queries(queries: Sequence[str], max_queries: int | None = None, fallback: str = "") -> list[str]:
    """Normalize whitespace, deduplicate case-insensitively while preserving order, and cap length."""
    deduped: list[str] = []
    seen: set[str] = set()

    for query in queries:
        cleaned = _clean_whitespace(query)
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cleaned)
        if max_queries is not None and len(deduped) >= max_queries:
            break

    if not deduped:
        fallback_clean = _clean_whitespace(fallback)
        if fallback_clean:
            deduped.append(fallback_clean)

    return deduped


def _extract_keyword_query(question: str) -> str:
    """Create a compact BM25 keyword view of a question by dropping common WH/function words."""
    stripped = _NON_WORD_RE.sub(" ", _clean_whitespace(question))
    tokens = [tok for tok in stripped.split() if tok.lower() not in _QUESTION_STOPWORDS]
    return " ".join(tokens)


def _baseline_single_query(question: str, missing_facts: Sequence[dict[str, Any]], max_facts: int) -> str:
    """Reproduce the original S2G-RAG single-query formulation as an anchor."""
    q_clean = _clean_whitespace(question)
    if not missing_facts:
        return q_clean

    phrases: list[str] = []
    for item in missing_facts[:max_facts]:
        if not isinstance(item, dict):
            continue
        target = _clean_whitespace(item.get("target"))
        slot = _clean_whitespace(item.get("slot"))
        description = _clean_whitespace(item.get("description"))
        if target and slot:
            phrases.append(f"{target} {slot}")
        elif description:
            phrases.append(description)

    return q_clean if not phrases else f"{q_clean} {' '.join(phrases)}"


def build_structured_queries(
    question: str,
    missing_facts: Sequence[dict[str, Any]] | None,
    max_queries: int = 4,
    max_facts: int | None = None,
    dataset_name: str | None = None,
) -> list[str]:
    """Generate multiple targeted BM25 queries deterministically from `(question, missing_facts)`."""
    if max_facts is None:
        max_facts = 1 if str(dataset_name or "").strip().lower() == "triviaqa" else 3

    max_queries = max(1, int(max_queries or 1))
    q_clean = _clean_whitespace(question)
    valid_facts = [item for item in (missing_facts or []) if isinstance(item, dict)]

    candidates: list[str] = []

    if not valid_facts:
        # Turn 0 or empty gap list: original question + keyword-focused variant
        candidates.append(q_clean)
        kw_query = _extract_keyword_query(q_clean)
        if kw_query and kw_query.lower() != q_clean.lower() and len(kw_query.split()) >= 2:
            candidates.append(kw_query)
        return dedupe_queries(candidates, max_queries=max_queries, fallback=q_clean)

    # 1. Per-gap sharp queries: target + slot (avoids diluting distinct hops/entities)
    per_gap_descriptions: list[str] = []
    per_gap_combined: list[str] = []

    for item in valid_facts[:max_facts]:
        target = _clean_whitespace(item.get("target"))
        slot = _clean_whitespace(item.get("slot"))
        description = _clean_whitespace(item.get("description"))

        if target and slot:
            candidates.append(f"{target} {slot}")
        elif target:
            candidates.append(target)

        if description:
            per_gap_descriptions.append(description)
            if target and target.lower() not in description.lower():
                per_gap_combined.append(f"{target} {description}")

    # 2. Original S2G-RAG combined anchor query (preserves baseline recall)
    candidates.append(_baseline_single_query(q_clean, valid_facts, max_facts=max_facts))

    # 3. Complementary description-based queries targeting the same missing info
    candidates.extend(per_gap_descriptions)
    candidates.extend(per_gap_combined)

    # 4. Question-level anchor (useful when gap phrasing drifts from Wikipedia wording)
    candidates.append(q_clean)

    return dedupe_queries(candidates, max_queries=max_queries, fallback=q_clean)


def _format_gaps_for_multiquery_prompt(missing_facts: Sequence[dict[str, Any]] | None, max_facts: int = 3) -> str:
    if not missing_facts:
        return "None (initial retrieval turn; decompose the question into focused Wikipedia search queries)."

    lines: list[str] = []
    for item in missing_facts[:max_facts]:
        if not isinstance(item, dict):
            continue
        category = _clean_whitespace(item.get("category")) or "other"
        target = _clean_whitespace(item.get("target"))
        slot = _clean_whitespace(item.get("slot"))
        description = _clean_whitespace(item.get("description"))

        parts = [p for p in [f"target={target}" if target else "", f"slot={slot}" if slot else "", description] if p]
        if parts:
            lines.append(f"- [{category}] " + " | ".join(parts))

    return "\n".join(lines) if lines else "None."


def parse_llm_queries_output(raw_text: str, max_queries: int = 4) -> list[str]:
    """Parse LLM JSON output `{"queries": [...]}` robustly, with line fallback."""
    if not raw_text:
        return []

    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    parsed = None
    try:
        parsed = json.loads(text)
    except Exception:
        match = _JSON_OBJ_RE.search(text)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except Exception:
                parsed = None

    if isinstance(parsed, dict):
        for key in ("queries", "search_queries", "query_list"):
            value = parsed.get(key)
            if isinstance(value, list):
                return dedupe_queries([str(x) for x in value if isinstance(x, (str, int, float))], max_queries=max_queries)

    if isinstance(parsed, list):
        return dedupe_queries([str(x) for x in parsed if isinstance(x, (str, int, float))], max_queries=max_queries)

    # Fallback: extract only explicitly bulleted/numbered list lines if JSON failed
    list_item_re = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.+)$")
    lines: list[str] = []
    for line in text.splitlines():
        m = list_item_re.match(line)
        if not m:
            continue
        cleaned = m.group(1).strip().strip('"').strip("'")
        if cleaned and not cleaned.startswith("{") and not cleaned.startswith("}"):
            lines.append(cleaned)
    return dedupe_queries(lines, max_queries=max_queries)


def build_queries_batch(
    questions: Sequence[str],
    missing_facts_batch: Sequence[Sequence[dict[str, Any]] | None],
    mode: str = "structured",
    max_queries: int = 4,
    dataset_name: str | None = None,
    call_reasoner_fn: Callable[..., list[str]] | None = None,
    gpt: bool = False,
) -> list[list[str]]:
    """Build one list of search queries per question in the batch.

    Modes:
    - ``structured``: deterministic rule-based queries from gap items.
    - ``llm``: LLM-generated queries (falls back to ``structured`` per item if empty).
    - ``hybrid``: combines LLM queries and structured anchor queries before RRF.
    """
    mode = str(mode or "structured").strip().lower()
    if mode not in {"structured", "llm", "hybrid"}:
        raise ValueError(f"Unsupported multiquery mode: {mode}. Expected structured, llm, or hybrid.")

    max_queries = max(1, int(max_queries or 1))
    structured_batch = [
        build_structured_queries(
            question=q,
            missing_facts=mf,
            max_queries=max_queries,
            dataset_name=dataset_name,
        )
        for q, mf in zip(questions, missing_facts_batch)
    ]

    if mode == "structured":
        return structured_batch

    if call_reasoner_fn is None:
        raise ValueError("call_reasoner_fn is required when multiquery mode is 'llm' or 'hybrid'.")

    max_facts = 1 if str(dataset_name or "").strip().lower() == "triviaqa" else 3
    llm_target_count = max_queries if mode == "llm" else max(2, max_queries - 1)

    task_contents: list[str] = []
    for question, missing_facts in zip(questions, missing_facts_batch):
        gap_block = _format_gaps_for_multiquery_prompt(missing_facts, max_facts=max_facts)
        user_prompt = (
            f"ORIGINAL QUESTION:\n{_clean_whitespace(question)}\n\n"
            f"MISSING FACTS TO FILL:\n{gap_block}\n\n"
            f"Generate up to {llm_target_count} diverse, concise BM25 search queries.\n"
            'Return ONLY JSON: {"queries": ["..."]}'
        )
        task_contents.append(user_prompt)

    raw_outputs = call_reasoner_fn(
        system_prefixes=MULTIQUERY_SYSTEM_PROMPT,
        task_contents=task_contents,
        gpt=gpt,
        temperature=0.0,
        top_p=1.0,
        max_new_tokens=128,
        do_sample=False,
    )

    final_batch: list[list[str]] = []
    for question, raw_output, structured_queries in zip(questions, raw_outputs, structured_batch):
        llm_queries = parse_llm_queries_output(raw_output, max_queries=llm_target_count)
        if mode == "llm":
            if llm_queries:
                final_batch.append(dedupe_queries(llm_queries, max_queries=max_queries, fallback=question))
            else:
                final_batch.append(structured_queries)
        else:
            # hybrid: interleave sharpest structured anchor + LLM paraphrases + remaining structured queries
            combined: list[str] = []
            if structured_queries:
                combined.append(structured_queries[0])
            combined.extend(llm_queries)
            combined.extend(structured_queries[1:])
            final_batch.append(dedupe_queries(combined, max_queries=max_queries, fallback=question))

    return final_batch


def reciprocal_rank_fusion(
    ranked_doc_id_lists: Sequence[Sequence[str]],
    rrf_k: int = 60,
    top_k: int = 6,
    query_weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked doc_id lists with Reciprocal Rank Fusion (RRF).

    Score(d) = sum_q w_q / (rrf_k + rank_q(d)), with 1-based rank_q(d).
    Returns a deterministically sorted list of `(doc_id, rrf_score)` pairs up to `top_k`.
    """
    if not ranked_doc_id_lists:
        return []

    if query_weights is None:
        weights = [1.0] * len(ranked_doc_id_lists)
    else:
        if len(query_weights) != len(ranked_doc_id_lists):
            raise ValueError("query_weights must match length of ranked_doc_id_lists.")
        weights = [float(w) for w in query_weights]

    rrf_k = max(1, int(rrf_k))
    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    seen_counter = 0

    for doc_ids, weight in zip(ranked_doc_id_lists, weights):
        local_seen: set[str] = set()
        rank = 0
        for doc_id in doc_ids:
            if not doc_id or doc_id in local_seen:
                continue
            local_seen.add(doc_id)
            rank += 1
            scores[doc_id] += weight / (rrf_k + rank)
            if doc_id not in best_rank or rank < best_rank[doc_id]:
                best_rank[doc_id] = rank
            if doc_id not in first_seen:
                first_seen[doc_id] = seen_counter
                seen_counter += 1

    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], best_rank[item[0]], first_seen[item[0]], item[0]),
    )
    return ranked[:top_k]


# ---------------------------------------------------------------------------
# Anchor-weighted, entity-aware, noise-filtered multi-query helpers
# ---------------------------------------------------------------------------
# Design motivated by failure analysis of v1 on HotpotQA dev [0, 50):
#  (1) Comparison questions: gap items often mention only ONE of the compared entities,
#      so per-gap queries starve the other entity -> add queries for uncovered entities.
#  (2) Generic / single-token targets and generic slots ("name", "identity") pull in
#      off-topic Wikipedia pages -> skip them, fall back to cleaned descriptions.
#  (3) Boilerplate and purpose clauses in descriptions ("Find the ...", "... to test the
#      Gordon-Irish Setter link") inject distractor terms -> strip them.
#  (4) Unweighted RRF with k=60 lets mediocre docs supported by several noisy queries
#      overtake the baseline's top docs -> the exact baseline query is always query #0
#      (the "anchor") with a higher fusion weight, plus a more selective rrf_k.

_GENERIC_SLOT_TOKENS = {
    "name", "names", "identity", "title", "entity", "person", "who", "what", "which",
    "answer", "other", "unknown", "value", "fact", "facts", "information", "info",
    "details", "detail", "specific",
}
_GENERIC_SLOT_STRONG = {"name", "names", "identity", "entity", "answer"}
_ENTITY_CONNECTORS = {"of", "the", "de", "la", "le", "von", "van", "der", "del", "da", "di", "du"}
_LEADING_NON_ENTITY = _QUESTION_STOPWORDS | {
    "were", "was", "is", "are", "did", "does", "do", "has", "have", "had", "can", "could",
    "in", "on", "at", "for", "from", "by", "as", "between", "name", "according", "although",
}
_DQUOTE_RE = re.compile(r"[\"\u201c\u201d]([^\"\u201c\u201d]{2,80})[\"\u201c\u201d]")
_SQUOTE_RE = re.compile(r"(?:(?<=\s)|^)'([^']{2,80})'(?=[\s?.,;:!]|$)")

_DESC_MISSING_RE = re.compile(
    r"\s+(?:is|are)\s+(?:still\s+)?(?:missing|needed|required|unknown|unclear|not\s+(?:provided|given|mentioned|stated|specified))\b.*$",
    re.I,
)
_DESC_PURPOSE_RE = re.compile(
    r"[\s,;]+(?:in\s+order\s+to|so\s+that|to\s+(?:determine|verify|confirm|test|check|see|establish|answer|find\s+out|compare|know|identify|assess|evaluate)|needed|required|necessary|which\s+(?:is|would|will)|that\s+(?:is|would|will))\b.*$",
    re.I,
)
_DESC_LEADING_VERB_RE = re.compile(
    r"^(?:please\s+)?(?:find(?:\s+out)?|identify|determine|retrieve|look\s+up|search\s+for|get|confirm|verify|check|need)\s+",
    re.I,
)
_DESC_ARTICLE_ADJ_RE = re.compile(r"^(?:the|a|an)\s+(?:specific|exact|actual|precise|full|correct)\s+", re.I)
_DESC_NAME_OF_RE = re.compile(r"^(?:the\s+)?(?:specific\s+)?name\s+of\s+(?:the\s+)?", re.I)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Bidirectional high-frequency Wikipedia QA abbreviations
_ABBREV_TO_FULL: dict[str, str] = {
    "u.s.": "United States",
    "u.s.a.": "United States",
    "usa": "United States",
    "us": "United States",
    "u.k.": "United Kingdom",
    "uk": "United Kingdom",
    "wwii": "World War II",
    "ww2": "World War II",
    "wwi": "World War I",
    "ww1": "World War I",
    "nyc": "New York City",
    "ussr": "Soviet Union",
    "un": "United Nations",
    "eu": "European Union",
    "nba": "National Basketball Association",
    "nfl": "National Football League",
    "mlb": "Major League Baseball",
    "nhl": "National Hockey League",
    "ncaa": "National Collegiate Athletic Association",
    "nasa": "National Aeronautics and Space Administration",
    "bbc": "British Broadcasting Corporation",
    "ceo": "Chief Executive Officer",
    "mp": "Member of Parliament",
    "sen.": "Senator",
    "rep.": "Representative",
    "pres.": "President",
    "st.": "Saint",
}
_FULL_TO_ABBREV: dict[str, str] = {
    "united states of america": "US",
    "united states": "US",
    "united kingdom": "UK",
    "world war ii": "WWII",
    "world war i": "WWI",
    "new york city": "NYC",
    "soviet union": "USSR",
    "united nations": "UN",
    "european union": "EU",
}
_DISAMBIG_RE = re.compile(r"\(disambiguation\)\s*$", re.I)
_LIST_NOISE_RE = re.compile(r"^(?:list|index|outline)\s+of\b", re.I)
_PAREN_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")

MULTIQUERY_SYSTEM_PROMPT_V2 = """You are a search query generator for an iterative multi-hop Wikipedia QA system that uses BM25 (keyword) retrieval.

You receive an ORIGINAL QUESTION, the MISSING FACTS still needed, and a BASELINE QUERY that has ALREADY been executed.
Generate additional short keyword queries that retrieve Wikipedia pages the baseline query may have missed.

Rules:
- Copy entity names EXACTLY as written in the question or missing facts (no paraphrasing of names).
- Write one query per distinct entity or missing fact. For comparison questions (two or more entities), write a separate query for EACH compared entity.
- Keep each query 2 to 8 words: entity name + the attribute/relation needed (e.g. "Henry Roth nationality").
- Do NOT include instruction or filler words such as find, missing, determine, specific, information, question.
- Do NOT repeat the baseline query and do NOT answer the question.

Output format (strict):
Return ONLY one JSON object and nothing else:
{"queries": ["query 1", "query 2"]}
""".strip()

DMQR_SYSTEM_PROMPT = """You are a Diverse Multi-Query Rewriter for an iterative multi-hop Wikipedia QA system using BM25 (keyword) retrieval.

You receive:
- ORIGINAL QUESTION
- EVIDENCE COLLECTED SO FAR (sentences already retrieved in earlier turns)
- MISSING FACTS TO FILL (gaps identified by the sufficiency judge)
- BASELINE QUERY (already executed, do not repeat it)

Select ONLY the strategies that add genuinely new lexical terms (1 to 3 queries total; omit any strategy that would duplicate another or the baseline):
1. "kwr" (Information Equality / Evidence-Grounded Keywords): Resolve any bridge entity already revealed in EVIDENCE COLLECTED SO FAR or isolate an uncovered comparison entity as concise BM25 keywords (3 to 10 words).
2. "cce" (Information Reduction / Core Content): Strip descriptive clutter and keep only the bare target entity and missing attribute (2 to 8 words).
3. "par" (Information Expansion / Pseudo-Answer Bridge Hypothesis): If the missing Wikipedia entity or target fact is not yet named in the question or evidence, add a short BM25 query including the most likely entity title or answer keyword from world knowledge to overcome lexical mismatch (3 to 10 words).

Rules:
- Keep every query short, keyword-rich, and BM25-friendly (no full conversational sentences, no filler words like "find", "determine", "missing").
- Do not repeat the baseline query and do not output near-identical paraphrases across keys.
- Return ONLY one JSON object containing the selected non-empty keys among "kwr", "cce", "par".

Example 1:
ORIGINAL QUESTION: In what city was the engineer who designed the famous wrought-iron lattice tower in Paris born?
EVIDENCE COLLECTED SO FAR: [Title: Eiffel Tower] The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, named after the engineer Gustave Eiffel.
MISSING FACTS TO FILL: - [bridge_entity] target: engineer of Eiffel Tower | slot: birthplace
Output:
{"kwr": "Gustave Eiffel birthplace born", "par": "Gustave Eiffel born Dijon France"}

Example 2:
ORIGINAL QUESTION: Which scientist was born earlier, Marie Curie or Albert Einstein?
EVIDENCE COLLECTED SO FAR: [Title: Marie Curie] Marie Curie was born on 7 November 1867 in Warsaw.
MISSING FACTS TO FILL: - [attribute] target: Albert Einstein | slot: birth date
Output:
{"kwr": "Albert Einstein birth date born", "cce": "Albert Einstein born"}
""".strip()

_DMQR_REFUSAL_PHRASES = (
    "not enough information",
    "cannot determine",
    "cannot be determined",
    "i don't know",
    "i do not know",
    "no additional query",
    "no query needed",
    "insufficient information",
    "n/a",
)


def _content_tokens(text: Any) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall(str(text or "").lower())
        if len(tok) >= 3 and tok not in _QUESTION_STOPWORDS
    }


def build_anchor_query(
    question: str,
    missing_facts: Sequence[dict[str, Any]] | None,
    max_facts: int | None = None,
    dataset_name: str | None = None,
) -> str:
    """Exact replica of `build_query_from_missing` in inference_bm25.py (the baseline query)."""
    if max_facts is None:
        max_facts = 1 if str(dataset_name or "").strip().lower() == "triviaqa" else 3

    if not missing_facts:
        return question

    phrases: list[str] = []
    for item in list(missing_facts)[:max_facts]:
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


def extract_question_entities(question: str, max_entities: int = 4) -> list[str]:
    """Heuristically extract multi-token named-entity spans (and quoted titles) from a question."""
    text = _clean_whitespace(question)
    if not text:
        return []

    entities: list[str] = []
    for regex in (_DQUOTE_RE, _SQUOTE_RE):
        for match in regex.finditer(text):
            quoted = _clean_whitespace(match.group(1)).strip(" ,.;:?!")
            if quoted:
                entities.append(quoted)

    spans: list[list[str]] = []
    current: list[str] = []

    def flush() -> None:
        while current and current[-1].lower() in _ENTITY_CONNECTORS:
            current.pop()
        if current:
            spans.append(list(current))
        current.clear()

    for idx, raw in enumerate(text.split()):
        token = raw.strip("\"\u201c\u201d()[]{}")
        core = token.rstrip(",.;:?!")
        breaks_after = core != token or raw.endswith(("\"", "\u201d", ")", "]"))
        if core.endswith(("'s", "\u2019s")):
            core = core[:-2]
            breaks_after = True
        core = core.strip("'\u2019")

        if not core:
            flush()
            continue

        is_cap = core[0].isupper() or (core[0].isdigit() and bool(current))
        if idx == 0 and core.lower() in _LEADING_NON_ENTITY:
            is_cap = False

        if is_cap:
            current.append(core)
        elif current and core.lower() in _ENTITY_CONNECTORS:
            current.append(core)
        else:
            flush()

        if breaks_after:
            flush()
    flush()

    for span in spans:
        has_alpha_cap = any(tok[0].isupper() for tok in span if tok[0].isalpha())
        if len(span) >= 2 and has_alpha_cap:
            entities.append(" ".join(span))

    return dedupe_queries(entities, max_queries=max_entities)


def clean_gap_description(description: Any) -> str:
    """Strip instruction boilerplate and purpose clauses from a gap description."""
    text = _clean_whitespace(description)
    if not text:
        return ""
    text = re.sub(r"[\"\u201c\u201d]", " ", text)
    text = re.sub(r"(?:(?<=\s)|^)'|'(?=[\s?.,;:!]|$)", " ", text)
    text = _clean_whitespace(text)
    text = _DESC_MISSING_RE.sub("", text)
    text = _DESC_PURPOSE_RE.sub("", text)
    text = _DESC_LEADING_VERB_RE.sub("", text)
    text = _DESC_ARTICLE_ADJ_RE.sub("", text)
    text = _DESC_NAME_OF_RE.sub("", text)
    return _clean_whitespace(text).strip(" ,.;:?!-")


def _is_specific_target(target: str) -> bool:
    """True if the gap target looks like a concrete named entity (multi-token, capitalized)."""
    t = _clean_whitespace(target)
    if not t:
        return False
    tokens = t.split()
    if len(tokens) < 2:
        return False
    return any(tok[0].isupper() for tok in tokens if tok[0].isalpha())


def _is_generic_slot(slot: str) -> bool:
    tokens = _TOKEN_RE.findall(str(slot or "").lower())
    if not tokens:
        return True
    if any(tok in _GENERIC_SLOT_STRONG for tok in tokens):
        return True
    return all(tok in _GENERIC_SLOT_TOKENS for tok in tokens)


def _entity_is_covered(entity: str, targets: Sequence[str]) -> bool:
    ent = entity.lower()
    for target in targets:
        tgt = _clean_whitespace(target).lower()
        if len(tgt) >= 3 and (ent in tgt or tgt in ent):
            return True
    return False


def expand_abbreviations_in_query(query: str) -> str | None:
    """Create a lexical variant by expanding/contracting common Wikipedia QA abbreviations.

    Returns None if no high-confidence abbreviation pattern matches.
    """
    text = _clean_whitespace(query)
    if not text:
        return None

    # 1. Expand dotted/acronym abbreviations (case-sensitive for short 2-letter tokens like US/UK/UN/EU/MP)
    tokens = text.split()
    expanded_tokens: list[str] = []
    changed = False
    for tok in tokens:
        keep_dot = tok.strip(",;:?!")
        no_dot = tok.strip(",.;:?!")
        low_dot = keep_dot.lower()
        low_plain = no_dot.lower()
        # Require uppercase for ambiguous 2-letter acronyms (avoid turning pronoun "us" into "United States")
        if low_dot in _ABBREV_TO_FULL and low_dot not in {"us", "uk", "un", "eu", "mp"}:
            expanded_tokens.append(_ABBREV_TO_FULL[low_dot])
            changed = True
            continue
        if low_plain in {"us", "uk", "un", "eu", "mp"}:
            if no_dot.isupper():
                expanded_tokens.append(_ABBREV_TO_FULL[low_plain])
                changed = True
                continue
        elif low_plain in _ABBREV_TO_FULL:
            expanded_tokens.append(_ABBREV_TO_FULL[low_plain])
            changed = True
            continue
        expanded_tokens.append(tok)

    if changed:
        candidate = _clean_whitespace(" ".join(expanded_tokens))
        if candidate.lower() != text.lower():
            return candidate

    # 2. Reverse direction: contract long canonical names to common abbreviation
    low_text = text.lower()
    for full_phrase, short_form in _FULL_TO_ABBREV.items():
        if re.search(rf"\b{re.escape(full_phrase)}\b", low_text):
            candidate = re.sub(rf"\b{re.escape(full_phrase)}\b", short_form, text, flags=re.I)
            candidate = _clean_whitespace(candidate)
            if candidate.lower() != text.lower():
                return candidate

    return None


def _normalize_title_key(text: Any) -> str:
    cleaned = _NON_WORD_RE.sub(" ", _clean_whitespace(text).lower())
    return _clean_whitespace(cleaned)


def _is_disambiguation_title(title: str) -> bool:
    return bool(_DISAMBIG_RE.search(_clean_whitespace(title)))


def _is_list_noise_title(title: str) -> bool:
    return bool(_LIST_NOISE_RE.match(_clean_whitespace(title)))


def _extract_target_entity_keys(
    question: str,
    missing_facts: Sequence[dict[str, Any]] | None,
) -> set[str]:
    """Normalized multi-token entity names from question + Judge targets for title-aware rescoring."""
    keys: set[str] = set()
    for ent in extract_question_entities(question):
        key = _normalize_title_key(ent)
        if len(key.split()) >= 2:
            keys.add(key)
    for item in missing_facts or []:
        if not isinstance(item, dict):
            continue
        target = _clean_whitespace(item.get("target"))
        if _is_specific_target(target):
            key = _normalize_title_key(target)
            if len(key.split()) >= 2:
                keys.add(key)
    return keys


def rescore_rrf_by_title(
    fused: Sequence[tuple[str, float]],
    corpus: Any,
    question: str = "",
    missing_facts: Sequence[dict[str, Any]] | None = None,
    disambig_factor: float = 0.25,
    list_factor: float = 0.65,
    entity_title_boost: float = 1.35,
) -> list[tuple[str, float]]:
    """Zero-reindex title-aware post-rescoring of RRF candidates.

    - Demotes Wikipedia ``(disambiguation)`` and ``List of ...`` noise pages (unless requested).
    - Boosts candidate articles whose title matches a multi-token entity from the question or gaps.
    """
    if not fused:
        return []

    q_low = _clean_whitespace(question).lower()
    allow_disambig = "disambiguation" in q_low
    allow_list = "list of" in q_low
    entity_keys = _extract_target_entity_keys(question, missing_facts)

    rescored: list[tuple[int, str, float]] = []
    for orig_idx, (doc_id, score) in enumerate(fused):
        title = ""
        if doc_id in corpus:
            record = corpus[doc_id]
            title = str(record.get("title", "") or "")

        mult = 1.0
        if title:
            if not allow_disambig and _is_disambiguation_title(title):
                mult *= disambig_factor
            elif not allow_list and _is_list_noise_title(title):
                mult *= list_factor
            elif entity_keys:
                full_key = _normalize_title_key(title)
                base_key = _normalize_title_key(_PAREN_SUFFIX_RE.sub("", title))
                if full_key in entity_keys or (base_key and base_key in entity_keys):
                    mult *= entity_title_boost

        rescored.append((orig_idx, doc_id, float(score) * mult))

    rescored.sort(key=lambda item: (-item[2], item[0]))
    return [(doc_id, score) for _, doc_id, score in rescored]


def build_structured_aux_queries_v2(
    question: str,
    missing_facts: Sequence[dict[str, Any]] | None,
    max_aux: int = 3,
    dataset_name: str | None = None,
    abbrev_expand: bool = False,
) -> list[str]:
    """Auxiliary (non-anchor) rule-based queries for v2: specific gaps, uncovered entities, clean descriptions."""
    max_aux = max(0, int(max_aux or 0))
    if max_aux == 0:
        return []

    max_facts = 1 if str(dataset_name or "").strip().lower() == "triviaqa" else 3
    facts = [item for item in (missing_facts or []) if isinstance(item, dict)][:max_facts]

    per_gap: list[str] = []
    descriptions: list[str] = []
    targets: list[str] = []

    for item in facts:
        target = _clean_whitespace(item.get("target"))
        slot = _clean_whitespace(item.get("slot"))
        if target:
            targets.append(target)

        if target and slot and _is_specific_target(target) and not _is_generic_slot(slot):
            per_gap.append(f"{target} {slot}")
            continue

        cleaned = clean_gap_description(item.get("description"))
        if cleaned and len(cleaned.split()) >= 2:
            descriptions.append(cleaned)
        elif target and _is_specific_target(target):
            per_gap.append(target)

    question_entities = extract_question_entities(question)
    if facts:
        entity_queries = [e for e in question_entities if not _entity_is_covered(e, targets)]
    else:
        # No gap items: only decompose multi-entity questions (single-entity -> anchor only).
        entity_queries = question_entities if len(question_entities) >= 2 else []

    abbrev_queries: list[str] = []
    if abbrev_expand:
        for seed in per_gap + entity_queries + descriptions:
            variant = expand_abbreviations_in_query(seed)
            if variant:
                abbrev_queries.append(variant)
                break
        if not abbrev_queries:
            q_variant = expand_abbreviations_in_query(_extract_keyword_query(question))
            if q_variant:
                abbrev_queries.append(q_variant)

    candidates = per_gap + entity_queries + descriptions + abbrev_queries
    anchor_key = _clean_whitespace(build_anchor_query(question, facts, dataset_name=dataset_name)).lower()
    candidates = [c for c in candidates if _clean_whitespace(c).lower() != anchor_key]
    return dedupe_queries(candidates, max_queries=max_aux)


def _filter_llm_queries_v2(
    queries: Sequence[str],
    question: str,
    missing_facts: Sequence[dict[str, Any]] | None,
    anchor: str,
    max_queries: int,
) -> list[str]:
    """Drift guard: keep LLM queries that are short and lexically grounded in question/gaps."""
    reference_parts = [question]
    for item in missing_facts or []:
        if isinstance(item, dict):
            reference_parts.extend(
                str(item.get(key) or "") for key in ("target", "slot", "description")
            )
    reference = _content_tokens(" ".join(reference_parts))
    anchor_key = _clean_whitespace(anchor).lower()

    kept: list[str] = []
    for query in queries:
        cleaned = _clean_whitespace(query)
        if not cleaned or cleaned.lower() == anchor_key:
            continue
        if len(cleaned.split()) > 16:
            continue
        if not (_content_tokens(cleaned) & reference):
            continue
        kept.append(cleaned)
    return dedupe_queries(kept, max_queries=max_queries)


def _format_evidence_for_dmqr_prompt(evidence_context: Any, max_chars: int = 1200) -> str:
    """Format accumulated evidence compactly for the DMQR prompt (keeping most recent turns)."""
    text = str(evidence_context or "").strip()
    if not text:
        return "(none yet)"
    if len(text) <= max_chars:
        return text
    return "... " + text[-max_chars:].lstrip()


def parse_dmqr_output(raw_text: Any) -> dict[str, str]:
    """Parse adaptive DMQR JSON output into a `{strategy: query}` dict (`kwr`, `par`, `cce`)."""
    text = str(raw_text or "").strip()
    if not text:
        return {}

    cleaned = re.sub(r"^```(?:json)?\s*", "", text)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        match = _JSON_OBJ_RE.search(cleaned)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except Exception:
                parsed = None

    result: dict[str, str] = {}
    if isinstance(parsed, dict):
        lowered = {str(k).strip().lower(): v for k, v in parsed.items()}
        for key in ("kwr", "par", "cce"):
            val = lowered.get(key)
            if isinstance(val, str):
                q = _clean_whitespace(val)
                if q:
                    result[key] = q
            elif isinstance(val, list):
                for item in val:
                    q = _clean_whitespace(item)
                    if q:
                        result[key] = q
                        break
        if result:
            return result

        # Fallback if the model emitted {"queries": [...]} instead of strategy keys
        queries_val = lowered.get("queries")
        if isinstance(queries_val, list):
            for key, item in zip(("kwr", "par", "cce"), queries_val):
                q = _clean_whitespace(item)
                if q:
                    result[key] = q
            return result

    fallback_queries = parse_llm_queries_output(text, max_queries=3)
    for key, q in zip(("kwr", "par", "cce"), fallback_queries):
        if q:
            result[key] = q
    return result


def _token_jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union)


def _filter_dmqr_queries(
    strategy_queries: dict[str, str],
    question: str,
    missing_facts: Sequence[dict[str, Any]] | None,
    evidence_context: Any,
    anchor: str,
    max_queries: int = 3,
    diversity_jaccard_cap: float = 0.85,
) -> list[str]:
    """Filter adaptive DMQR queries with strategy-specific grounding and lexical diversity checks.

    - ``kwr`` and ``cce`` must share content tokens with `question + missing_facts + evidence`.
    - ``par`` (Pseudo-Answer Expansion) may introduce new parametric entity/answer terms to overcome
      BM25 lexical mismatch, while still rejecting refusals, overly long strings, or near-duplicates.
    """
    reference_parts = [str(question or ""), str(evidence_context or "")]
    for item in missing_facts or []:
        if isinstance(item, dict):
            reference_parts.extend(
                str(item.get(key) or "") for key in ("target", "slot", "description")
            )
    reference_tokens = _content_tokens(" ".join(reference_parts))
    anchor_clean = _clean_whitespace(anchor)
    anchor_key = anchor_clean.lower()
    anchor_tokens = _content_tokens(anchor_clean)

    kept: list[str] = []
    kept_token_sets: list[set[str]] = [anchor_tokens] if anchor_tokens else []

    for strategy in ("kwr", "par", "cce"):
        raw_q = strategy_queries.get(strategy)
        if not raw_q:
            continue
        cleaned = _clean_whitespace(raw_q).strip("\"'")
        low = cleaned.lower()
        if not cleaned or low == anchor_key or low in {"none", "null", "empty"}:
            continue
        if any(phrase in low for phrase in _DMQR_REFUSAL_PHRASES):
            continue
        words = cleaned.split()
        if len(words) < 2 or len(words) > 14:
            continue

        q_tokens = _content_tokens(cleaned)
        if not q_tokens:
            continue

        # kwr and cce must stay grounded in question + evidence + gaps; par may introduce new bridge terms
        if strategy in ("kwr", "cce") and reference_tokens and not (q_tokens & reference_tokens):
            continue

        # Enforce genuine lexical diversity across queries (DMQR-RAG criterion)
        if any(_token_jaccard(q_tokens, prev) >= diversity_jaccard_cap for prev in kept_token_sets):
            continue

        kept.append(cleaned)
        kept_token_sets.append(q_tokens)
        if len(kept) >= max_queries:
            break

    return dedupe_queries(kept, max_queries=max_queries)


def build_queries_batch_v2(
    questions: Sequence[str],
    missing_facts_batch: Sequence[Sequence[dict[str, Any]] | None],
    mode: str = "structured",
    max_queries: int = 4,
    dataset_name: str | None = None,
    call_reasoner_fn: Callable[..., list[str]] | None = None,
    gpt: bool = False,
    anchor_weight: float = 2.0,
    return_trusted_mask: bool = False,
    abbrev_expand: bool = False,
    evidence_contexts_batch: Sequence[Any] | None = None,
):
    """v2 multi-query builder. Query #0 is ALWAYS the exact baseline query (anchor).

    Returns `(query_lists, weight_lists)` where weight_lists[i][0] == anchor_weight and the
    remaining auxiliary queries have weight 1.0.

    Modes (all anchored):
    - ``structured``: anchor + rule-based auxiliary queries.
    - ``llm``: anchor + LLM auxiliary queries (fallback to structured aux if none survive filtering).
    - ``hybrid``: anchor + interleaved LLM and structured auxiliary queries.
    - ``dmqr``: anchor + adaptive Evidence-Aware Diverse Multi-Query Rewrites (KWR / PAR / CCE),
      respecting adaptive query count (1..3 aux) with fallback to structured aux only if empty.
    """
    mode = str(mode or "structured").strip().lower()
    if mode not in {"structured", "llm", "hybrid", "dmqr"}:
        raise ValueError(
            f"Unsupported multiquery mode: {mode}. Expected structured, llm, hybrid, or dmqr."
        )

    max_queries = max(1, int(max_queries or 1))
    max_aux = max_queries - 1

    anchors = [
        build_anchor_query(q, mf, dataset_name=dataset_name)
        for q, mf in zip(questions, missing_facts_batch)
    ]
    structured_aux = [
        build_structured_aux_queries_v2(
            q, mf, max_aux=max_aux, dataset_name=dataset_name, abbrev_expand=abbrev_expand
        )
        for q, mf in zip(questions, missing_facts_batch)
    ]

    evidences = (
        list(evidence_contexts_batch)
        if evidence_contexts_batch is not None
        else ["" for _ in questions]
    )

    llm_aux: list[list[str]] = [[] for _ in questions]
    if mode == "dmqr" and max_aux > 0:
        if call_reasoner_fn is None:
            raise ValueError("call_reasoner_fn is required when multiquery mode is 'dmqr'.")

        max_facts = 1 if str(dataset_name or "").strip().lower() == "triviaqa" else 3
        task_contents = []
        for question, missing_facts, evidence, anchor in zip(
            questions, missing_facts_batch, evidences, anchors
        ):
            gap_block = _format_gaps_for_multiquery_prompt(missing_facts, max_facts=max_facts)
            ev_block = _format_evidence_for_dmqr_prompt(evidence)
            task_contents.append(
                f"ORIGINAL QUESTION:\n{_clean_whitespace(question)}\n\n"
                f"EVIDENCE COLLECTED SO FAR:\n{ev_block}\n\n"
                f"MISSING FACTS TO FILL:\n{gap_block}\n\n"
                f"BASELINE QUERY (already executed, do not repeat):\n{_clean_whitespace(anchor)}\n\n"
                f"Select up to {min(3, max_aux)} diverse strategies among kwr, cce, par.\n"
                'Return ONLY JSON: {"kwr": "...", "cce": "...", "par": "..."}'
            )

        raw_outputs = call_reasoner_fn(
            system_prefixes=DMQR_SYSTEM_PROMPT,
            task_contents=task_contents,
            gpt=gpt,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=128,
            do_sample=False,
        )
        for i, raw_output in enumerate(raw_outputs):
            parsed_map = parse_dmqr_output(raw_output)
            llm_aux[i] = _filter_dmqr_queries(
                parsed_map,
                questions[i],
                missing_facts_batch[i],
                evidences[i],
                anchors[i],
                max_queries=max_aux,
            )
    elif mode in {"llm", "hybrid"} and max_aux > 0:
        if call_reasoner_fn is None:
            raise ValueError("call_reasoner_fn is required when multiquery mode is 'llm' or 'hybrid'.")

        max_facts = 1 if str(dataset_name or "").strip().lower() == "triviaqa" else 3
        abbrev_hint = (
            "\nAlso expand abbreviations or use standard Wikipedia aliases/synonyms when helpful "
            '(e.g., "US" <-> "United States", "WWII" <-> "World War II").'
            if abbrev_expand
            else ""
        )
        task_contents: list[str] = []
        for question, missing_facts, anchor in zip(questions, missing_facts_batch, anchors):
            gap_block = _format_gaps_for_multiquery_prompt(missing_facts, max_facts=max_facts)
            task_contents.append(
                f"ORIGINAL QUESTION:\n{_clean_whitespace(question)}\n\n"
                f"MISSING FACTS TO FILL:\n{gap_block}\n\n"
                f"BASELINE QUERY (already executed, do not repeat):\n{_clean_whitespace(anchor)}\n\n"
                f"Generate up to {max_aux} additional short BM25 queries.{abbrev_hint}\n"
                'Return ONLY JSON: {"queries": ["..."]}'
            )

        raw_outputs = call_reasoner_fn(
            system_prefixes=MULTIQUERY_SYSTEM_PROMPT_V2,
            task_contents=task_contents,
            gpt=gpt,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=96,
            do_sample=False,
        )
        for i, raw_output in enumerate(raw_outputs):
            parsed = parse_llm_queries_output(raw_output, max_queries=max_aux + 2)
            llm_aux[i] = _filter_llm_queries_v2(
                parsed, questions[i], missing_facts_batch[i], anchors[i], max_queries=max_aux
            )

    query_lists: list[list[str]] = []
    weight_lists: list[list[float]] = []
    trusted_masks: list[list[bool]] = []
    for i, anchor in enumerate(anchors):
        struct_keys = {_clean_whitespace(q).lower() for q in structured_aux[i] if _clean_whitespace(q)}
        if mode == "structured":
            aux = structured_aux[i]
        elif mode in {"llm", "dmqr"}:
            aux = llm_aux[i] or structured_aux[i]
        else:
            interleaved: list[str] = []
            for pair_idx in range(max(len(llm_aux[i]), len(structured_aux[i]))):
                if pair_idx < len(structured_aux[i]):
                    interleaved.append(structured_aux[i][pair_idx])
                if pair_idx < len(llm_aux[i]):
                    interleaved.append(llm_aux[i][pair_idx])
            aux = interleaved

        anchor_key = _clean_whitespace(anchor).lower()
        aux = [q for q in aux if _clean_whitespace(q).lower() != anchor_key]
        aux = dedupe_queries(aux, max_queries=max_aux) if aux else []

        q_full = [anchor] + aux
        query_lists.append(q_full)
        weight_lists.append([float(anchor_weight)] + [1.0] * len(aux))
        # Anchor is position 0 (False for single-aux-rank1 bypass); deterministic structured aux queries are True
        trusted_masks.append([False] + [(_clean_whitespace(q).lower() in struct_keys) for q in aux])

    if return_trusted_mask:
        return query_lists, weight_lists, trusted_masks
    return query_lists, weight_lists


def bm25_multiquery_rrf_search_batch(
    searcher: Any,
    corpus: Any,
    query_lists_batch: Sequence[Sequence[str]],
    all_past_doc_ids: Sequence[Sequence[str]],
    k: int = 6,
    remove_repeat_docs: bool = True,
    rrf_k: int = 60,
    rrf_candidate_k: int = 50,
    query_weights_batch: Sequence[Sequence[float] | None] | None = None,
    anchor_protect: int = 0,
    filter_aware_depth: bool = False,
    require_consensus_or_trusted_rank1: bool = False,
    trusted_rank1_mask_batch: Sequence[Sequence[bool] | None] | None = None,
    rescued_insert_pos: int | None = None,
    title_rescore: bool = False,
    questions_batch: Sequence[str] | None = None,
    missing_facts_batch: Sequence[Sequence[dict[str, Any]] | None] | None = None,
) -> tuple[list[list[str]], list[list[str]], list[list[str]]]:
    """Run multi-query BM25 search + RRF fusion with strict 1-to-1 batch alignment.

    Returns `(titles_batch, texts_batch, doc_ids_batch)` matching `bm25_search_batch`.

    - ``query_weights_batch``: optional per-query fusion weights, aligned with each query list
      (weights stay aligned even if some queries return no hits).
    - ``anchor_protect``: if > 0, the top-N filtered docs of query #0 (anchor) are always kept,
      and the remaining slots are filled by RRF.
    - ``filter_aware_depth``: if True, search deep enough that filtering already-seen docs never
      starves a list (search depth = max(candidate_k, 50) + #past docs), then truncate each
      filtered list to ``rrf_candidate_k``. With this, the anchor list is identical to the
      baseline's single-query ranking. Left False for exact v1 reproducibility.
    """
    if len(query_lists_batch) != len(all_past_doc_ids):
        raise ValueError("query_lists_batch and all_past_doc_ids must have the same length.")
    if query_weights_batch is not None and len(query_weights_batch) != len(query_lists_batch):
        raise ValueError("query_weights_batch must have the same length as query_lists_batch.")

    past_doc_id_sets = (
        [set(x) for x in all_past_doc_ids]
        if remove_repeat_docs
        else [set() for _ in all_past_doc_ids]
    )
    candidate_k = max(int(k), int(rrf_candidate_k))
    anchor_protect = max(0, int(anchor_protect or 0))

    titles_batch: list[list[str]] = []
    texts_batch: list[list[str]] = []
    doc_ids_batch: list[list[str]] = []

    for query_index, query_list in enumerate(query_lists_batch):
        ranked_lists: list[list[str]] = []
        kept_weights: list[float] = []
        kept_trusted: list[bool] = []
        anchor_list: list[str] = []
        past_set = past_doc_id_sets[query_index]

        raw_weights = None
        if query_weights_batch is not None and query_weights_batch[query_index] is not None:
            raw_weights = list(query_weights_batch[query_index])
            if len(raw_weights) != len(query_list):
                raise ValueError("Each weight list must match the length of its query list.")

        raw_trusted = None
        if trusted_rank1_mask_batch is not None and trusted_rank1_mask_batch[query_index] is not None:
            raw_trusted = list(trusted_rank1_mask_batch[query_index])
            if len(raw_trusted) != len(query_list):
                raise ValueError("Each trusted mask must match the length of its query list.")

        search_depth = (
            max(candidate_k, 50) + len(past_set) if filter_aware_depth else candidate_k
        )

        for q_pos, query_text in enumerate(query_list):
            q_str = _clean_whitespace(query_text)
            if not q_str:
                continue

            hits = searcher.search(q_str, k=search_depth)
            filtered_for_query: list[str] = []
            for hit in hits:
                doc_id = hit.docid
                if doc_id not in corpus:
                    continue
                if remove_repeat_docs and doc_id in past_set:
                    continue
                filtered_for_query.append(doc_id)

            if filter_aware_depth:
                filtered_for_query = filtered_for_query[:candidate_k]

            if q_pos == 0:
                anchor_list = filtered_for_query

            if filtered_for_query:
                ranked_lists.append(filtered_for_query)
                kept_weights.append(raw_weights[q_pos] if raw_weights is not None else 1.0)
                kept_trusted.append(bool(raw_trusted[q_pos]) if raw_trusted is not None else (q_pos > 0))

        weights = kept_weights if raw_weights is not None else None
        q_text_for_title = (
            questions_batch[query_index]
            if questions_batch is not None and query_index < len(questions_batch)
            else (query_list[0] if query_list else "")
        )
        mf_for_title = (
            missing_facts_batch[query_index]
            if missing_facts_batch is not None and query_index < len(missing_facts_batch)
            else None
        )

        if title_rescore and anchor_list:
            # Demote Wikipedia (disambiguation) pages out of the protected anchor slots
            allow_disambig = "disambiguation" in _clean_whitespace(q_text_for_title).lower()
            if not allow_disambig:
                non_disambig = [
                    d_id
                    for d_id in anchor_list
                    if not _is_disambiguation_title(str(corpus[d_id].get("title", "") or ""))
                ]
                disambig = [d_id for d_id in anchor_list if d_id not in set(non_disambig)]
                anchor_list = non_disambig + disambig

        if anchor_protect > 0 and anchor_list:
            protected = anchor_list[: min(anchor_protect, k)]
            protected_set = set(protected)
            slots_remaining = max(0, k - len(protected))
            fused_all = reciprocal_rank_fusion(
                ranked_doc_id_lists=ranked_lists,
                rrf_k=rrf_k,
                top_k=sum(len(lst) for lst in ranked_lists),
                query_weights=weights,
            )
            if title_rescore:
                fused_all = rescore_rrf_by_title(
                    fused_all,
                    corpus=corpus,
                    question=q_text_for_title,
                    missing_facts=mf_for_title,
                )

            if require_consensus_or_trusted_rank1:
                support_counts: dict[str, int] = defaultdict(int)
                trusted_rank1_docs: set[str] = set()
                for lst, is_trusted in zip(ranked_lists, kept_trusted):
                    unique_in_lst = list(dict.fromkeys(lst))
                    for d_id in unique_in_lst:
                        support_counts[d_id] += 1
                    if is_trusted and unique_in_lst:
                        trusted_rank1_docs.add(unique_in_lst[0])

                selected_rrf = [
                    doc_id
                    for doc_id, _ in fused_all
                    if doc_id not in protected_set
                    and (support_counts[doc_id] >= 2 or doc_id in trusted_rank1_docs)
                ][:slots_remaining]
            else:
                selected_rrf = [doc_id for doc_id, _ in fused_all if doc_id not in protected_set][:slots_remaining]

            if rescued_insert_pos is not None and selected_rrf:
                ins = max(0, min(int(rescued_insert_pos), len(protected)))
                combined = protected[:ins] + selected_rrf + protected[ins:]
            else:
                combined = protected + selected_rrf

            if len(combined) < k:
                used = set(combined)
                for a_doc in anchor_list:
                    if a_doc not in used:
                        combined.append(a_doc)
                        used.add(a_doc)
                        if len(combined) >= k:
                            break
            if len(combined) < k:
                used = set(combined)
                for doc_id, _ in fused_all:
                    if doc_id not in used:
                        combined.append(doc_id)
                        used.add(doc_id)
                        if len(combined) >= k:
                            break

            final_doc_ids = combined[:k]
        else:
            fused = reciprocal_rank_fusion(
                ranked_doc_id_lists=ranked_lists,
                rrf_k=rrf_k,
                top_k=sum(len(lst) for lst in ranked_lists) if title_rescore else k,
                query_weights=weights,
            )
            if title_rescore:
                fused = rescore_rrf_by_title(
                    fused,
                    corpus=corpus,
                    question=q_text_for_title,
                    missing_facts=mf_for_title,
                )[:k]
            final_doc_ids = [doc_id for doc_id, _ in fused]

        fused = [(doc_id, 0.0) for doc_id in final_doc_ids]

        top_titles: list[str] = []
        top_texts: list[str] = []
        top_doc_ids: list[str] = []

        for doc_id, _score in fused:
            doc_record = corpus[doc_id]
            top_doc_ids.append(doc_id)
            top_titles.append(doc_record.get("title", "No results found."))
            top_texts.append(doc_record.get("text", "No results found."))

        if not top_titles:
            top_doc_ids = [""]
            top_titles = ["No results found."]
            top_texts = ["No results found."]

        titles_batch.append(top_titles)
        texts_batch.append(top_texts)
        doc_ids_batch.append(top_doc_ids)

    return titles_batch, texts_batch, doc_ids_batch
