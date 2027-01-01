"""Bridge connecting PIXIR API ``web_search=true`` requests to decoupled PIXIR Search."""

from __future__ import annotations

from typing import Any

from pixir.search.context_builder import BuiltContext, ContextBudgetConfig, build_rag_context
from pixir.search.retriever import Retriever
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer


class RAGService:
    """Adapts ``Retriever`` + ``build_rag_context`` for API endpoints."""

    def __init__(
        self,
        retriever: Retriever,
        tokenizer: PIXIRTokenizer,
        budget_cfg: ContextBudgetConfig | None = None,
    ) -> None:
        self.retriever = retriever
        self.tokenizer = tokenizer
        self.budget_cfg = budget_cfg if budget_cfg is not None else ContextBudgetConfig()

    def search_sources(self, query: str, *, top_k: int | None = None) -> list[dict[str, Any]]:
        """Retrieve ranked citations without invoking the Transformer."""
        passages = self.retriever.retrieve(query)
        if top_k is not None:
            passages = passages[:top_k]
        out: list[dict[str, Any]] = []
        for idx, passage in enumerate(passages, start=1):
            chk = passage.chunk
            raw_snippet = " ".join(chk.text.split())
            snippet = raw_snippet[:320].rstrip() + "..." if len(raw_snippet) > 320 else raw_snippet
            out.append(
                {
                    "id": idx,
                    "title": chk.title or chk.url,
                    "url": chk.url,
                    "snippet": snippet,
                    "score": round(float(passage.score), 4),
                }
            )
        return out

    def build_context(self, question: str) -> BuiltContext:
        """Retrieve passages and pack them strictly within the 512-token context budget."""
        passages = self.retriever.retrieve(question)
        return build_rag_context(question, passages, self.tokenizer, self.budget_cfg)
