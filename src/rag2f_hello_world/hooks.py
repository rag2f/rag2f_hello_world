"""Minimal hooks for the hello world RAG2F plugin."""

from __future__ import annotations

import hashlib
import logging

from rag2f.core.dto.indiana_jones_dto import RetrievedItem
from rag2f.core.morpheus.decorators import hook
from rag2f.core.xfiles.exceptions import NotFound

from rag2f_hello_world.repository import InMemoryVectorRepository

logger = logging.getLogger(__name__)

EMBEDDER_ID = "hello_world"
REPOSITORY_ID = "hello_world_repo"


def _get_repo(rag2f) -> InMemoryVectorRepository:
    result = rag2f.xfiles.execute_get(REPOSITORY_ID)
    if result.is_error() or result.repository is None:
        raise RuntimeError("Repository not available; plugin not activated")
    return result.repository


def _get_embedder(rag2f):
    embedder = rag2f.optimus_prime.get(EMBEDDER_ID)
    if embedder is None:
        raise RuntimeError("Embedder not available; plugin not activated")
    return embedder


@hook("get_id_input_text", priority=10)
def get_id_input_text(track_id: str | None, text: str, *, rag2f):
    """Create a deterministic id based on the input text."""
    if track_id:
        return track_id
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return digest


@hook("check_duplicated_input_text", priority=10)
def check_duplicated_input_text(duplicated: bool, track_id: str, text: str, *, rag2f):
    """Check if a document with the same id already exists."""
    if duplicated:
        return duplicated
    repo = _get_repo(rag2f)
    try:
        repo.get(track_id)
        return True
    except NotFound:
        return False


@hook("handle_text_foreground", priority=10)
def handle_text_foreground(done: bool, track_id: str, text: str, *, rag2f):
    """Store the text with its embedding in the repository."""
    if done:
        return done
    repo = _get_repo(rag2f)
    embedder = _get_embedder(rag2f)

    embedding = embedder.getEmbedding(text, normalize=True)
    repo.insert(
        track_id,
        {
            "id": track_id,
            "text": text,
            "embedding": embedding,
            "metadata": {"length": len(text)},
        },
    )
    logger.debug("Stored text id=%s len=%d", track_id, len(text))
    return True


@hook("indiana_jones_retrieve", priority=10)
def indiana_jones_retrieve(
    result, query: str, k: int, return_mode, for_synthesize: bool, *, rag2f
):
    """Retrieve best matching documents using vector search."""
    if result.is_error():
        return result

    repo = _get_repo(rag2f)
    embedder = _get_embedder(rag2f)
    query_embedding = embedder.getEmbedding(query, normalize=True)
    docs = repo.vector_search(query_embedding, top_k=k)

    result.items = [
        RetrievedItem(
            id=str(doc["id"]),
            text=str(doc.get("text", "")),
            metadata=doc.get("metadata", {}),
            score=doc.get("_score"),
        )
        for doc in docs
    ]
    logger.debug("Retrieved %d items for query", len(result.items))
    return result


@hook("indiana_jones_synthesize", priority=10)
def indiana_jones_synthesize(result, retrieve_result, return_mode, kwargs, *, rag2f):
    """Create a minimal response based on the top retrieved item."""
    if result.is_error():
        return result

    if not retrieve_result.items:
        result.response = "No results found."
        result.used_source_ids = []
        return result

    top = retrieve_result.items[0]
    result.response = f"Best match: {top.text}"
    result.used_source_ids = [top.id]
    return result
