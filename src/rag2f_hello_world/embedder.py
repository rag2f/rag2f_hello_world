"""Minimal embedder implementation for the hello world plugin."""

from __future__ import annotations

import logging
import math

logger = logging.getLogger(__name__)


class SimpleEmbedder:
    """Deterministic embedder with a tiny fixed-size vector.

    This is intentionally simple and dependency-free so it's easy to understand.
    """

    def __init__(self, size: int = 8):
        if size <= 0:
            raise ValueError("size must be positive")
        self._size = size

    @property
    def size(self) -> int:
        """Return the expected embedding size."""
        return self._size

    def getEmbedding(self, text: str, *, normalize: bool = False) -> list[float]:
        """Return a deterministic embedding for the given text.

        Args:
            text: Input text.
            normalize: Whether to L2-normalize the vector.

        Returns:
            Vector of floats with length == size.
        """
        if text is None:
            text = ""

        vector = [0.0 for _ in range(self._size)]
        for idx, ch in enumerate(text):
            bucket = idx % self._size
            vector[bucket] += float(ord(ch))

        if normalize:
            norm = math.sqrt(sum(value * value for value in vector))
            if norm > 0:
                vector = [value / norm for value in vector]

        logger.debug("Generated embedding len=%d normalize=%s", self._size, normalize)
        return vector
