"""Skip a real-model test when the Hugging Face hub is offline and the model cannot load.

The local_only real-model tests load a model on first use and download it when it is not cached.
On a host where huggingface_hub runs in offline mode and the model is not in the local cache (the
Windows test host), the load cannot succeed: the host is not provisioned for the test, which says
nothing about semdex. There the test skips and names the load error.

The skip keys on offline mode plus a failing LOAD, not on the error's type: fastembed and chonkie
both catch the hub's cache-miss error and raise their own without chaining it (fastembed a bare
ValueError, chonkie an ImportError from its sentence-transformers fallback), so a cause-chain match
refuses the very cases it is for. Wrap only the load, never the assertions, so a wrong result is
never turned into a skip; with the hub online every failure still fails the test.
"""

from __future__ import annotations

import importlib
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest

from semdex.composition import build_embedding

if TYPE_CHECKING:
    from collections.abc import Generator

    from semdex.domain.enums import EmbeddingBackend

__all__ = ["require_embedding_model", "skip_if_model_missing_offline"]


def _hub_offline() -> bool:
    """Return True when huggingface_hub is installed and runs in offline mode."""
    try:
        constants = importlib.import_module("huggingface_hub.constants")
    except ImportError:
        return False
    return bool(constants.is_offline_mode())


@contextmanager
def skip_if_model_missing_offline(what: str) -> Generator[None]:
    """Run a model load; skip the test when it fails while the hub is offline.

    Args:
        what: Names the model or provider in the skip reason.

    Raises:
        Exception: Whatever the load raised, when the hub is online.
    """
    try:
        yield
    except Exception as exc:
        if not _hub_offline():
            raise
        pytest.skip(f"{what}: the Hugging Face hub is offline and the model did not load from the cache ({exc})")


def require_embedding_model(backend: EmbeddingBackend, *, model: str | None = None) -> None:
    """Load the backend's model with no placeholder fallback, or skip as above.

    fastembed otherwise falls back to the placeholder embedding when its model cannot load, so a
    test meant for the real model would run on the placeholder without saying so.

    Args:
        backend: The embedding backend the test needs.
        model: The model id; None loads the backend's own default.
    """
    with skip_if_model_missing_offline(model or backend.value):
        build_embedding(backend, model=model, allow_fallback=False)
