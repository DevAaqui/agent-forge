"""Long-term vector memory: store texts, retrieve the most similar ones.

Brute-force cosine similarity over a NumPy matrix. That is exact and fast enough for
tens of thousands of entries; beyond that you would reach for an ANN index (FAISS,
HNSW) or a vector database, behind the same ``add`` / ``search`` interface.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from agent_forge.memory.embeddings import Embedder, HashingEmbedder
from agent_forge.tools.base import FunctionTool


class MemoryRecord(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)


class MemoryHit(BaseModel):
    record: MemoryRecord
    score: float


class VectorMemory:
    """An in-memory vector store with optional JSON persistence."""

    def __init__(self, embedder: Embedder | None = None, *, path: str | Path | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.path = Path(path) if path else None
        self.records: list[MemoryRecord] = []
        self._matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)
        if self.path and self.path.exists():
            self._load()

    def __len__(self) -> int:
        return len(self.records)

    def add(self, text: str, **metadata: Any) -> MemoryRecord:
        record = MemoryRecord(text=text, metadata=metadata)
        self.records.append(record)
        self._matrix = np.vstack([self._matrix, self.embedder.embed([text])])
        if self.path:
            self.save()
        return record

    def search(self, query: str, *, k: int = 3, min_score: float = 0.05) -> list[MemoryHit]:
        if not self.records:
            return []
        scores = self._matrix @ self.embedder.embed([query])[0]
        best = np.argsort(-scores)[:k]
        return [
            MemoryHit(record=self.records[i], score=round(float(scores[i]), 4))
            for i in best
            if scores[i] >= min_score
        ]

    def delete(self, record_id: str) -> bool:
        for i, record in enumerate(self.records):
            if record.id == record_id:
                del self.records[i]
                self._matrix = np.delete(self._matrix, i, axis=0)
                if self.path:
                    self.save()
                return True
        return False

    # -- persistence ----------------------------------------------------------------

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("no path given")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [r.model_dump() for r in self.records]
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def _load(self) -> None:
        assert self.path is not None
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.records = [MemoryRecord.model_validate(r) for r in payload]
        if self.records:
            self._matrix = self.embedder.embed([r.text for r in self.records])

    # -- agent tools ----------------------------------------------------------------

    def as_tools(self) -> list[FunctionTool]:
        """``remember`` / ``recall`` tools so an agent can manage its own long-term memory."""

        def remember(text: str) -> str:
            """Store a fact in long-term memory so it can be recalled in future tasks.

            Args:
                text: A self-contained statement worth remembering.
            """
            record = self.add(text, source="agent")
            return f"Stored memory {record.id}."

        def recall(query: str, k: int = 3) -> str:
            """Search long-term memory for facts related to the query.

            Args:
                query: What you are trying to remember.
                k: Maximum number of memories to return.
            """
            hits = self.search(query, k=k)
            if not hits:
                return "No relevant memories."
            return "\n".join(f"- ({h.score:.2f}) {h.record.text}" for h in hits)

        return [FunctionTool(remember), FunctionTool(recall)]
