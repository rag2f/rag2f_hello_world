from __future__ import annotations

import os
from pathlib import Path

import pytest
from rag2f.core.dto.indiana_jones_dto import ReturnMode
from rag2f.core.dto.result_dto import StatusCode
from rag2f.core.rag2f import RAG2F

from rag2f_hello_world.embedder import SimpleEmbedder
from rag2f_hello_world.repository import InMemoryVectorRepository


def test_embedder_deterministic():
    """Embeddings should be deterministic and size-stable."""
    embedder = SimpleEmbedder(size=8)
    vec1 = embedder.getEmbedding("hello", normalize=True)
    vec2 = embedder.getEmbedding("hello", normalize=True)
    assert vec1 == vec2
    assert len(vec1) == embedder.size


def test_repository_vector_search():
    """Repository should return the closest match first."""
    embedder = SimpleEmbedder(size=8)
    repo = InMemoryVectorRepository(name="test", embedding_size=embedder.size)

    repo.insert("a", {"text": "pizza margarita", "embedding": embedder.getEmbedding("pizza")})
    repo.insert("b", {"text": "red apple", "embedding": embedder.getEmbedding("apple")})

    results = repo.vector_search(embedder.getEmbedding("pizza"), top_k=1)
    assert results[0]["id"] == "a"


@pytest.mark.asyncio
async def test_rag2f_insert_and_search():
    """RAG2F should insert and retrieve items via hooks."""
    root = Path(__file__).resolve().parents[1]
    rag2f = await RAG2F.create(
        plugins_folder=str(root / "src") + os.sep,
        config={"rag2f": {"embedder_default": "hello_world"}},
    )

    text_a = "RAG2F makes retrieval pipelines pluggable."
    text_b = "Hello world plugins keep examples simple."

    result_a = rag2f.johnny5.execute_handle_text_foreground(text_a)
    result_b = rag2f.johnny5.execute_handle_text_foreground(text_b)
    assert result_a.is_ok()
    assert result_b.is_ok()

    search_result = rag2f.indiana_jones.execute_search(
        text_b, k=1, return_mode=ReturnMode.WITH_ITEMS
    )
    assert search_result.is_ok()
    assert search_result.items is not None
    assert search_result.items[0].text == text_b


@pytest.mark.asyncio
async def test_duplicate_insert_returns_error():
    """Duplicate input should return a DUPLICATE status."""
    root = Path(__file__).resolve().parents[1]
    rag2f = await RAG2F.create(
        plugins_folder=str(root / "src") + os.sep,
        config={"rag2f": {"embedder_default": "hello_world"}},
    )

    text = "Duplicate check example"
    first = rag2f.johnny5.execute_handle_text_foreground(text)
    second = rag2f.johnny5.execute_handle_text_foreground(text)

    assert first.is_ok()
    assert second.is_error()
    assert second.detail.code == StatusCode.DUPLICATE
