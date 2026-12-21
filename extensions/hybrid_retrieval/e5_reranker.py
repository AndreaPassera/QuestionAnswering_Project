from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from extensions.hybrid_retrieval.scoring import compute_hybrid_scores
from utils.e5_utils import (
    build_e5_passage_text,
    build_e5_query_text,
    build_kirag_style_document,
)


def _average_pool(
    last_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply attention-masked mean pooling over token embeddings."""
    mask = attention_mask.unsqueeze(-1).bool()  # (B, L) -> (B, L, 1)
    masked_hidden = last_hidden_states.masked_fill(~mask, 0.0)  # (B, L, D)
    summed = masked_hidden.sum(dim=1)  # (B, D)
    counts = mask.sum(dim=1).clamp(min=1).to(last_hidden_states.dtype)  # (B, 1)
    return summed / counts


class E5Reranker:
    """Two-stage semantic reranker powered by E5 bi-encoder embeddings."""

    def __init__(
        self,
        model_name: str = "intfloat/e5-base-v2",
        device: Optional[str] = None,
        batch_size: int = 32,
        max_length: int = 512,
        use_fp16: bool = False,
        enable_cache: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(
                f"Invalid batch_size: {batch_size}. Expected batch_size > 0."
            )
        if max_length <= 0:
            raise ValueError(
                f"Invalid max_length: {max_length}. Expected max_length > 0."
            )

        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.enable_cache = enable_cache
        self._doc_cache: dict[tuple[str, bool], torch.Tensor] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)

        if self.use_fp16 and self.device.startswith("cuda"):
            self.model.to(device=self.device, dtype=torch.float16)
        else:
            self.model.to(device=self.device)

        self.model.eval()


    def clear_cache(self) -> None:
        """Clear cached document embeddings and reset hit/miss counters."""
        self._doc_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

        

    @torch.inference_mode()
    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        """Encode already-prefixed texts into L2-normalized float32 CPU embeddings."""
        if isinstance(texts, str):
            raise TypeError(
                "encode() expects a sequence of strings, not a single str."
            )
        if len(texts) == 0:
            return torch.empty((0, 0), dtype=torch.float32)

        chunks: list[torch.Tensor] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            outputs = self.model(**encoded)

            embeddings = _average_pool(
                outputs.last_hidden_state, encoded["attention_mask"]
            )
            embeddings = F.normalize(embeddings.float(), p=2, dim=1).cpu()
            chunks.append(embeddings)

        return torch.cat(chunks, dim=0)


    @torch.inference_mode()
    def _encode_passages_with_cache(
        self,
        prefixed_passages: Sequence[str],
        cache_keys: Optional[Sequence[Optional[tuple[str, bool]]]] = None,
    ) -> torch.Tensor:
        """Encode already-prefixed passages into L2-normalized float32 CPU embeddings using the cache."""
        if isinstance(prefixed_passages, str):
            raise TypeError(
                "_encode_passages_with_cache() expects a sequence of strings, not a single str."
            )
        if not self.enable_cache or cache_keys is None:
            return self.encode(prefixed_passages)
        if len(cache_keys) != len(prefixed_passages):
            raise ValueError(
                "cache_keys and prefixed_passages must have the same length."
            )
        if len(prefixed_passages) == 0:
            return torch.empty((0, 0), dtype=torch.float32)

        missing_texts: list[str] = []
        missing_entries: list[tuple[int, Optional[tuple[str, bool]]]] = []
        pending_keys: set[tuple[str, bool]] = set()

        for idx, (text, key) in enumerate(zip(prefixed_passages, cache_keys)):
            if key is None:
                missing_texts.append(text)
                missing_entries.append((idx, None))
            elif key in self._doc_cache:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                if key not in pending_keys:
                    pending_keys.add(key)
                    missing_texts.append(text)
                    missing_entries.append((idx, key))

        uncached_embs: dict[int, torch.Tensor] = {}
        if missing_texts:
            new_embs = self.encode(missing_texts)
            for emb, (idx, key) in zip(new_embs, missing_entries):
                if key is None:
                    uncached_embs[idx] = emb
                else:
                    self._doc_cache[key] = emb.to(torch.float16)

        ordered_embs = [
            uncached_embs[idx] if key is None else self._doc_cache[key].float()
            for idx, key in enumerate(cache_keys)
        ]
        return torch.stack(ordered_embs, dim=0)


    def score_passages(self, query: str, passages: Sequence[str],cache_keys: Optional[Sequence[Optional[tuple[str, bool]]]] = None,) -> list[float]:
        """Compute cosine similarities between one raw query and N document strings."""
        if isinstance(passages, str):
            raise TypeError(
                "score_passages() expects a sequence of strings, not a single str."
            )
        if len(passages) == 0:
            return []

        prefixed_query = build_e5_query_text(query)
        prefixed_passages = [build_e5_passage_text(p) for p in passages]

        query_emb = self.encode([prefixed_query])
        passage_embs = self._encode_passages_with_cache(prefixed_passages, cache_keys)

        return (passage_embs @ query_emb.squeeze(0)).tolist()


    def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        top_k: Optional[int] = None,
        scoring_mode: str = "e5_only",
        alpha: float = 0.5,
        rrf_k: int = 60,
        title_key: str = "title",
        text_key: str = "text",
        score_key: str = "score",
        doc_id_key: str = "doc_id",
        use_kirag_format: bool = True,
    ) -> list[dict[str, Any]]:
        """Rerank generic candidate dicts using E5 embeddings and hybrid scoring."""
        if top_k is not None and top_k < 0:
            raise ValueError(
                f"Invalid top_k: {top_k}. Expected top_k >= 0 or None."
            )
        if not candidates or top_k == 0:
            return []

        if use_kirag_format:
            passages = [
                build_kirag_style_document(c.get(title_key, ""), c.get(text_key, ""))
                for c in candidates
            ]
        else:
            passages = [str(c.get(text_key) or "").strip() for c in candidates]

        bm25_scores = [
            float(c[score_key]) if c.get(score_key) is not None else 0.0
            for c in candidates
        ]

        cache_keys = [
            (str(c[doc_id_key]), use_kirag_format)
            if c.get(doc_id_key) is not None
            else None
            for c in candidates
        ]

        e5_scores = self.score_passages(query, passages, cache_keys=cache_keys)

        hybrid_scores = compute_hybrid_scores(
            bm25_scores,
            e5_scores,
            mode=scoring_mode,
            alpha=alpha,
            rrf_k=rrf_k,
        )

        reranked = [
            {
                **cand,
                "bm25_score": bm25_s,
                "e5_score": e5_s,
                "hybrid_score": hyb_s,
                "orig_rank": rank,
            }
            for rank, (cand, bm25_s, e5_s, hyb_s) in enumerate(
                zip(candidates, bm25_scores, e5_scores, hybrid_scores),
                start=1,
            )
        ]

        reranked.sort(key=lambda item: item["hybrid_score"], reverse=True)
        return reranked[:top_k] if top_k is not None else reranked