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

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)

        if self.use_fp16 and self.device.startswith("cuda"):
            self.model.to(device=self.device, dtype=torch.float16)
        else:
            self.model.to(device=self.device)

        self.model.eval()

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

    def score_passages(self, query: str, passages: Sequence[str]) -> list[float]:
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
        passage_embs = self.encode(prefixed_passages)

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
        e5_scores = self.score_passages(query, passages)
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