# -*- coding: utf-8 -*-
"""Sentence-BERT (SBERT) sentence-level pre-ranking and filtering for S2G-RAG.

Scores candidate sentences (`title + ": " + sentence`) against the question and clean
S2G-Judge gap phrases using a pretrained bi-encoder (`sentence-transformers/all-MiniLM-L6-v2`
by default, ~45 MB in FP16 on GPU, pure `transformers` + PyTorch MEAN pooling and cosine
similarity without extra pip dependencies).

Intended to reduce Selector prompt length and counter bottom-of-prompt position bias by
pruning low-similarity sentences down to `top_k` and reordering kept documents by their
highest-scoring sentence (`doc_max`) while preserving intra-document sentence order.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from utils.multiquery_rrf import clean_gap_description

DEFAULT_SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_ENCODER_CACHE: dict[tuple[str, str], "SBERTEncoder"] = {}


def _clean_ws(text: Any) -> str:
    return " ".join(str(text or "").strip().split())


def build_sbert_query_views(
    question: str,
    missing_facts: Sequence[dict[str, Any]] | None = None,
    max_facts: int = 3,
) -> list[str]:
    """Build compact semantic query views for SBERT: original question + clean gap phrases."""
    views: list[str] = []
    seen: set[str] = set()

    def _add(text: str) -> None:
        cleaned = _clean_ws(text)
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            views.append(cleaned)

    _add(question)
    for item in list(missing_facts or [])[:max_facts]:
        if not isinstance(item, dict):
            continue
        target = _clean_ws(item.get("target"))
        slot = _clean_ws(item.get("slot"))
        desc = clean_gap_description(item.get("description"))
        added_item = False
        if target and slot:
            _add(f"{target} {slot}")
            added_item = True
        if desc and len(desc.split()) >= 2:
            _add(desc)
            added_item = True
        if not added_item and target:
            _add(target)

    return views or [""]


class SBERTEncoder:
    """Pure-transformers Sentence-BERT bi-encoder using MEAN pooling and L2 normalization."""

    def __init__(self, model_name: str = DEFAULT_SBERT_MODEL, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(device)
        self.model.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 128, max_length: int = 256):
        """Return L2-normalized sentence embeddings as a float32 CPU/GPU tensor `[N, D]`."""
        import torch
        import torch.nn.functional as F

        items = [str(t or "") for t in texts]
        if not items:
            return torch.empty((0, 0), dtype=torch.float32)

        all_embs = []
        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                encoded = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                outputs = self.model(**encoded)
                token_embeddings = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).type_as(token_embeddings)
                summed = (token_embeddings * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                mean_pooled = (summed / counts).float()
                normalized = F.normalize(mean_pooled, p=2, dim=1)
                all_embs.append(normalized.cpu())

        return torch.cat(all_embs, dim=0)


def get_sbert_encoder(
    model_name: str = DEFAULT_SBERT_MODEL,
    device: str | None = None,
) -> SBERTEncoder:
    """Get or lazily initialize a cached SBERTEncoder."""
    import torch

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (model_name, resolved_device)
    if key not in _ENCODER_CACHE:
        print(f"[INFO] Loading SBERT sentence filter ({model_name}) on {resolved_device}")
        _ENCODER_CACHE[key] = SBERTEncoder(model_name=model_name, device=resolved_device)
    return _ENCODER_CACHE[key]


def _cosine_sim_matrix_python(
    query_vecs: Sequence[Sequence[float]],
    sent_vecs: Sequence[Sequence[float]],
) -> list[float]:
    """Compute max_q cosine_sim(q, s) per sentence using pure Python (for custom/test embed_fn)."""
    def _norm(vec: Sequence[float]) -> list[float]:
        n = math.sqrt(sum(float(x) * float(x) for x in vec))
        if n <= 1e-12:
            return [0.0 for _ in vec]
        return [float(x) / n for x in vec]

    q_norm = [_norm(v) for v in query_vecs]
    s_norm = [_norm(v) for v in sent_vecs]
    scores: list[float] = []
    for sv in s_norm:
        best = -1.0
        for qv in q_norm:
            dot = sum(a * b for a, b in zip(qv, sv))
            if dot > best:
                best = dot
        scores.append(best)
    return scores


def score_sentences_sbert(
    question: str,
    missing_facts: Sequence[dict[str, Any]] | None,
    sentences: Sequence[tuple[int, int, str, str]],
    model_name: str = DEFAULT_SBERT_MODEL,
    include_title: bool = True,
    embed_fn: Callable[[list[str]], Sequence[Sequence[float]]] | None = None,
) -> list[float]:
    """Return max cosine similarity score per sentence against `{question} U {gaps}`."""
    if not sentences:
        return []

    query_views = build_sbert_query_views(question, missing_facts)
    sent_texts = [
        f"{title}: {sent_text}" if (include_title and title and title != "N/A") else sent_text
        for (_doc_idx, _local_sid, title, sent_text) in sentences
    ]

    if embed_fn is not None:
        all_vecs = list(embed_fn(query_views + sent_texts))
        q_vecs = all_vecs[: len(query_views)]
        s_vecs = all_vecs[len(query_views) :]
        return _cosine_sim_matrix_python(q_vecs, s_vecs)

    import torch

    encoder = get_sbert_encoder(model_name=model_name)
    all_embs = encoder.encode(query_views + sent_texts)
    q_embs = all_embs[: len(query_views)]
    s_embs = all_embs[len(query_views) :]
    # Both q_embs and s_embs are L2-normalized -> dot product == cosine similarity
    sim_matrix = torch.matmul(s_embs, q_embs.T)
    max_scores = sim_matrix.max(dim=1).values
    return [float(x) for x in max_scores.tolist()]


def filter_and_order_sentences_sbert(
    question: str,
    missing_facts: Sequence[dict[str, Any]] | None,
    sentences: Sequence[tuple[int, int, str, str]],
    top_k: int = 36,
    min_per_doc: int = 1,
    order: str = "doc_max",
    model_name: str = DEFAULT_SBERT_MODEL,
    include_title: bool = True,
    embed_fn: Callable[[list[str]], Sequence[Sequence[float]]] | None = None,
) -> list[tuple[int, int, str, str]]:
    """Select and semantically reorder candidate sentences before the 4-bit LLM Selector.

    Args:
        sentences: list of `(doc_idx, local_sid, title, sentence_text)`.
        top_k: maximum number of sentences kept (<=0 keeps all sentences and only reorders).
        min_per_doc: minimum highest-scoring sentences guaranteed per document (if budget permits).
        order:
            - ``"doc_max"`` (default): order documents by their best sentence's SBERT score so a
              semantically relevant document at BM25 rank #4-#6 rises to the very top (`[1]..`),
              while preserving natural ascending `local_sid` order inside each document (keeps
              Wikipedia anaphora intact).
            - ``"sentence"``: sort kept sentences globally by descending SBERT cosine similarity.
    """
    if not sentences:
        return []

    order = str(order or "doc_max").strip().lower()
    if order not in {"doc_max", "sentence"}:
        raise ValueError(f"Unsupported SBERT sentence order: {order}. Expected 'doc_max' or 'sentence'.")

    scores = score_sentences_sbert(
        question=question,
        missing_facts=missing_facts,
        sentences=sentences,
        model_name=model_name,
        include_title=include_title,
        embed_fn=embed_fn,
    )

    indexed = [
        (idx, scores[idx], sentences[idx])
        for idx in range(len(sentences))
    ]

    keep_cap = len(indexed) if (top_k is None or int(top_k) <= 0) else min(int(top_k), len(indexed))
    min_per_doc = max(0, int(min_per_doc or 0))

    if keep_cap >= len(indexed):
        selected = list(indexed)
    else:
        selected_ids: set[int] = set()
        if min_per_doc > 0:
            by_doc: dict[int, list[tuple[int, float, tuple[int, int, str, str]]]] = {}
            for item in indexed:
                doc_idx = item[2][0]
                by_doc.setdefault(doc_idx, []).append(item)

            # Guarantee top `min_per_doc` sentences from each doc (prioritizing higher-scoring docs if budget is tight)
            doc_best = sorted(
                by_doc.items(),
                key=lambda kv: (-max(x[1] for x in kv[1]), kv[0]),
            )
            for _doc_idx, doc_items in doc_best:
                doc_sorted = sorted(doc_items, key=lambda x: (-x[1], x[2][1]))
                for item in doc_sorted[:min_per_doc]:
                    if len(selected_ids) < keep_cap:
                        selected_ids.add(item[0])

        remaining_sorted = sorted(
            (item for item in indexed if item[0] not in selected_ids),
            key=lambda x: (-x[1], x[2][0], x[2][1]),
        )
        for item in remaining_sorted:
            if len(selected_ids) >= keep_cap:
                break
            selected_ids.add(item[0])

        selected = [item for item in indexed if item[0] in selected_ids]

    if order == "sentence":
        selected.sort(key=lambda x: (-x[1], x[2][0], x[2][1]))
        return [item[2] for item in selected]

    # order == "doc_max": group by doc_idx, order docs by max SBERT score desc, keep natural local_sid asc inside each doc
    grouped: dict[int, list[tuple[int, float, tuple[int, int, str, str]]]] = {}
    for item in selected:
        grouped.setdefault(item[2][0], []).append(item)

    ordered_docs = sorted(
        grouped.items(),
        key=lambda kv: (-max(x[1] for x in kv[1]), kv[0]),
    )
    result: list[tuple[int, int, str, str]] = []
    for _doc_idx, doc_items in ordered_docs:
        doc_items.sort(key=lambda x: x[2][1])
        result.extend(item[2] for item in doc_items)
    return result
