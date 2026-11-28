"""A tiny, dependency-free local text embedder.

:class:`HashingEmbedder` uses the *hashing trick*: every word unigram and bigram is hashed
into one of ``dim`` buckets with a ±1 sign, counts are log-scaled and the vector is
L2-normalized. Cosine similarity between two vectors then approximates lexical overlap.

It is deterministic, needs no model download and runs anywhere, which makes it ideal for
tests and demos. It is *not* semantic: "car" and "automobile" do not match. Swap in any
object implementing :class:`Embedder` (e.g. a sentence-transformers model or a hosted
embeddings API) for real semantic recall.
"""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have i in is it its of on or that the this to "
    "was were will with what which who how do does did can you your".split()
)


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an array of shape ``(len(texts), dim)`` with unit-norm rows."""
        ...


def _stem(token: str) -> str:
    """A deliberately crude plural stripper ("agents" -> "agent"), enough for recall."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class HashingEmbedder:
    """Feature-hashing bag of unigrams + bigrams."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        # blake2b is stable across processes (unlike the built-in hash()).
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            features = tokens + [f"{a}_{b}" for a, b in itertools.pairwise(tokens)]
            for feature in features:
                index, sign = self._bucket(feature)
                matrix[row, index] += sign
            vector = np.sign(matrix[row]) * np.log1p(np.abs(matrix[row]))
            norm = np.linalg.norm(vector)
            matrix[row] = vector / norm if norm else vector
        return matrix
