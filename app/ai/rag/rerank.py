"""Cross-encoder reranking with FlashRank (local ONNX model, no API calls).

Default model: ms-marco-TinyBERT-L-2-v2 (~4 MB, ~25 ms for 5 passages on CPU).
Calibrated on live Gemini retrieval: answerable top scores 0.057-0.999,
unanswerable <= 0.001. MiniLM-L-12 was ~30x slower and no better here;
the multilingual MultiBERT ranked worse. Queries reach the reranker in
English because Urdu / Roman Urdu are rewritten first.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Protocol


class Reranker(Protocol):
    async def score(self, query: str, passages: list[str]) -> list[float]:
        """One relevance score in [0, 1] per passage, in input order."""
        ...


class FlashRankReranker:
    def __init__(self, model_name: str, *, cache_dir: Path, max_length: int = 256) -> None:
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._max_length = max_length
        self._ranker = None
        self._load_lock = threading.Lock()

    def _load(self):
        with self._load_lock:
            if self._ranker is None:
                from flashrank import Ranker  # heavy import: only when reranking is enabled

                self._cache_dir.mkdir(parents=True, exist_ok=True)
                self._ranker = Ranker(
                    model_name=self.model_name,
                    cache_dir=str(self._cache_dir),
                    max_length=self._max_length,
                )
        return self._ranker

    def _score_sync(self, query: str, passages: list[str]) -> list[float]:
        from flashrank import RerankRequest

        ranker = self._load()
        results = ranker.rerank(
            RerankRequest(query=query, passages=[{"id": i, "text": p} for i, p in enumerate(passages)])
        )
        scores = [0.0] * len(passages)
        for item in results:
            scores[int(item["id"])] = float(item["score"])
        return scores

    async def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        # CPU-bound ONNX inference: keep it off the event loop.
        return await asyncio.to_thread(self._score_sync, query, passages)

    async def warm_up(self) -> None:
        await asyncio.to_thread(self._load)
