"""
rag/embeddings.py

Factory function for the embedding model used to index and query documents.

Behavior:
    - If `OPENAI_API_KEY` is set in the environment, use OpenAI's
      `text-embedding-3-small` model via `langchain_openai.OpenAIEmbeddings`.
    - Otherwise, automatically fall back to a local HuggingFace sentence
      embedding model (`sentence-transformers/all-MiniLM-L6-v2`) via
      `langchain_huggingface.HuggingFaceEmbeddings`, which requires no API
      key and runs entirely on-device.

This lets the RAG pipeline work whether or not the person running the demo
has an OpenAI key configured. Whichever embedding model is chosen, the
SAME model must be used consistently for indexing and querying - mixing
embedding models produces meaningless similarity scores. See
`rag/vector_store.py`, which stores which "embedding kind" was used to
build a given persisted index and rebuilds if it detects a mismatch.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

DEFAULT_OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
DEFAULT_HF_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"


def embedding_kind() -> str:
    """
    Return which embedding backend will be used, without instantiating it:
    "openai" if an API key is configured, otherwise "huggingface".
    """
    return "openai" if os.getenv("OPENAI_API_KEY") else "huggingface"


def get_embeddings():
    """
    Build and return an embeddings object suitable for use with a
    LangChain vector store (`embed_documents` / `embed_query` interface).

    Returns:
        Either an `OpenAIEmbeddings` or `HuggingFaceEmbeddings` instance,
        depending on whether `OPENAI_API_KEY` is configured.
    """
    if embedding_kind() == "openai":
        # Imported lazily so the HuggingFace path never needs
        # langchain_openai installed with an active key to function.
        from langchain_openai import OpenAIEmbeddings

        model_name = os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_OPENAI_EMBEDDING_MODEL)
        return OpenAIEmbeddings(model=model_name)

    # No OpenAI key available - fall back to a local, free HuggingFace
    # sentence-transformers model. Imported lazily so this dependency is
    # only required when actually used.
    from langchain_huggingface import HuggingFaceEmbeddings

    model_name = os.getenv("HF_EMBEDDING_MODEL_NAME", DEFAULT_HF_EMBEDDING_MODEL)
    return HuggingFaceEmbeddings(model_name=model_name)
