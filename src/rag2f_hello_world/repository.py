"""In-memory repository with vector search for demo purposes."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

from rag2f.core.xfiles.capabilities import Capabilities, VectorSearchCapability
from rag2f.core.xfiles.exceptions import AlreadyExists, NotFound, NotSupported
from rag2f.core.xfiles.repository import RepositoryNativeMixin

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class StoredDocument:
    """Internal representation of a stored document."""

    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any]


class InMemoryVectorRepository(RepositoryNativeMixin):
    """Minimal in-memory repository supporting vector search."""

    def __init__(self, name: str, *, embedding_size: int):
        self._name = name
        self._embedding_size = embedding_size
        self._store: dict[str, StoredDocument] = {}

    @property
    def name(self) -> str:
        """Human-readable repository name."""
        return self._name

    def capabilities(self) -> Capabilities:
        """Return capabilities for this repository."""
        return Capabilities(
            vector_search=VectorSearchCapability(
                supported=True,
                dimensions=self._embedding_size,
                distance_metrics=("cosine",),
            )
        )

    def get(self, id: str, select: list[str] | None = None) -> dict[str, Any]:
        """Retrieve a document by id."""
        doc = self._store.get(id)
        if doc is None:
            raise NotFound(id, repository=self._name)
        result = {
            "id": doc.id,
            "text": doc.text,
            "embedding": list(doc.embedding),
            "metadata": dict(doc.metadata),
        }
        if select is not None:
            return {key: value for key, value in result.items() if key in select}
        return result

    def insert(self, id: str, item: dict[str, Any]) -> None:
        """Insert a new document."""
        if id in self._store:
            raise AlreadyExists(id, repository=self._name)

        embedding = item.get("embedding")
        if not isinstance(embedding, list):
            raise ValueError("embedding must be a list of floats")

        self._store[id] = StoredDocument(
            id=str(id),
            text=str(item.get("text", "")),
            embedding=[float(value) for value in embedding],
            metadata=dict(item.get("metadata", {})),
        )
        logger.debug("Inserted document id=%s into %s", id, self._name)

    def update(self, id: str, patch: dict[str, Any]) -> None:
        """Update an existing document (shallow merge)."""
        doc = self._store.get(id)
        if doc is None:
            raise NotFound(id, repository=self._name)

        if "text" in patch:
            doc.text = str(patch["text"])
        if "embedding" in patch:
            doc.embedding = [float(value) for value in patch["embedding"]]
        if "metadata" in patch:
            doc.metadata = dict(patch["metadata"])

    def delete(self, id: str) -> None:
        """Delete a document."""
        if id not in self._store:
            raise NotFound(id, repository=self._name)
        del self._store[id]

    def _get_native_handle(self, kind: str) -> object:
        """No native handle is exposed for this repository."""
        raise NotSupported("native", repository=self._name)

    def vector_search(
        self,
        embedding: list[float],
        top_k: int = 10,
        where: Any = None,
        select: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return top-k documents by cosine similarity."""
        if where is not None:
            raise NotSupported("filter", repository=self._name)

        scored: list[tuple[float, StoredDocument]] = []
        for doc in self._store.values():
            score = _cosine_similarity(embedding, doc.embedding)
            scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[dict[str, Any]] = []
        for score, doc in scored[: max(top_k, 0)]:
            result = {
                "id": doc.id,
                "text": doc.text,
                "metadata": dict(doc.metadata),
                "_score": score,
            }
            if select is not None:
                result = {key: value for key, value in result.items() if key in select}
            results.append(result)

        return results


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) != len(vec_b):
        logger.debug("Vector size mismatch %d != %d", len(vec_a), len(vec_b))
        return 0.0

    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
