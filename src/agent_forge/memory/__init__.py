"""Memory: short-term scratchpad, long-term vector store, episodic summaries."""

from agent_forge.memory.embeddings import Embedder, HashingEmbedder
from agent_forge.memory.episodic import EpisodicMemory
from agent_forge.memory.scratchpad import Scratchpad, trim_history
from agent_forge.memory.vector import MemoryHit, MemoryRecord, VectorMemory

__all__ = [
    "Embedder",
    "EpisodicMemory",
    "HashingEmbedder",
    "MemoryHit",
    "MemoryRecord",
    "Scratchpad",
    "VectorMemory",
    "trim_history",
]
