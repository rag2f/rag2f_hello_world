"""Minimal end-to-end demo using RAG2F with the hello world plugin."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Iterable

from rag2f.core.dto.indiana_jones_dto import ReturnMode
from rag2f.core.rag2f import RAG2F

logger = logging.getLogger(__name__)


async def build_rag2f() -> RAG2F:
    """Create a RAG2F instance with the local hello world plugin."""
    root = os.path.dirname(os.path.abspath(__file__))
    plugins_folder = os.path.join(root, "src", "")
    logging.getLogger("rag2f.core.morpheus.morpheus").setLevel(logging.CRITICAL)
    rag2f = await RAG2F.create(
        plugins_folder=plugins_folder,
        config={"rag2f": {"embedder_default": "hello_world"}},
    )
    return rag2f


async def run_demo(texts: Iterable[str], query: str) -> str:
    """Insert texts and run a query, returning the response string."""
    rag2f = await build_rag2f()

    for text in texts:
        result = rag2f.johnny5.execute_handle_text_foreground(text)
        if result.is_error():
            raise RuntimeError(f"Insert failed: {result.detail}")
        logger.info("Inserted id=%s", result.track_id)

    search_result = rag2f.indiana_jones.execute_search(
        query, k=1, return_mode=ReturnMode.WITH_ITEMS
    )
    if search_result.is_error():
        raise RuntimeError(f"Search failed: {search_result.detail}")

    logger.info("Search used sources: %s", search_result.used_source_ids)
    logger.info("Search response: %s", search_result.response)
    return search_result.response


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO)
    texts = [
        "RAG2F makes retrieval pipelines pluggable.",
        "Hello world plugins keep examples simple.",
    ]
    response = asyncio.run(run_demo(texts, query=texts[0]))
    print(response)


if __name__ == "__main__":
    main()
