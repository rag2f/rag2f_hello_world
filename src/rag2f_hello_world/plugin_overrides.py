"""Plugin lifecycle overrides for the hello world plugin."""

from __future__ import annotations

import logging

from rag2f.core.morpheus.decorators.plugin_decorator import plugin

from rag2f_hello_world.embedder import SimpleEmbedder
from rag2f_hello_world.hooks import EMBEDDER_ID, REPOSITORY_ID
from rag2f_hello_world.repository import InMemoryVectorRepository

logger = logging.getLogger(__name__)


@plugin
def activated(plugin, rag2f_instance):
    """Register the embedder and repository when the plugin activates."""
    embedder = SimpleEmbedder()
    rag2f_instance.optimus_prime.register(EMBEDDER_ID, embedder)

    repository = InMemoryVectorRepository(
        name="HelloWorldRepository",
        embedding_size=embedder.size,
    )
    result = rag2f_instance.xfiles.execute_register(
        id=REPOSITORY_ID,
        repository=repository,
        meta={"type": "memory", "domain": "hello_world"},
    )
    if result.is_error():
        logger.error("Failed to register repository: %s", result.detail)
    logger.debug("Hello world plugin activated")


@plugin
def deactivated(plugin, rag2f_instance):
    """Cleanup registry entries on deactivation."""
    rag2f_instance.optimus_prime.unregister(EMBEDDER_ID)
    rag2f_instance.xfiles.unregister(REPOSITORY_ID)
    logger.debug("Hello world plugin deactivated")
