"""
rag/vector_store.py

Builds (or loads, if already built) a persisted ChromaDB vector store over
the documents in `docs/`.

Key behavior:
    - On first run, documents are loaded, chunked, embedded, and written to
      a local persisted Chroma collection under `chroma_db/`.
    - On subsequent runs, if a persisted collection already exists AND was
      built with the same embedding backend (OpenAI vs. HuggingFace), it is
      loaded directly - embeddings are NOT recomputed.
    - If the embedding backend changes between runs (e.g. an API key was
      added/removed), the stale collection is detected via a small marker
      file and automatically rebuilt, since vectors from different
      embedding models are not comparable.

A process-local cache (`functools.lru_cache`) avoids reloading the store
from disk more than once per process, which matters because Streamlit
reruns the whole script on every interaction.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.embeddings import embedding_kind, get_embeddings
from rag.loader import DOCS_DIR, PROJECT_ROOT, load_documents

PERSIST_DIRECTORY: Path = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME: str = "government_schemes"

# Chunking configuration. 800/120 keeps each chunk small enough for precise
# retrieval while still preserving enough surrounding context (a full
# paragraph or two) for the LLM to summarize accurately.
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 120

_EMBEDDING_KIND_MARKER = ".embedding_kind"


def _chunk_documents(documents: List[Document]) -> List[Document]:
    """Split loaded documents into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def _existing_store_is_stale(persist_directory: Path, current_kind: str) -> bool:
    """
    Return True if a persisted store exists but was built with a different
    embedding backend than the one currently configured (or has no marker
    at all), meaning it must be rebuilt rather than reused.
    """
    marker_path = persist_directory / _EMBEDDING_KIND_MARKER
    if not marker_path.exists():
        return True
    return marker_path.read_text(encoding="utf-8").strip() != current_kind


def _write_embedding_kind_marker(persist_directory: Path, kind: str) -> None:
    persist_directory.mkdir(parents=True, exist_ok=True)
    (persist_directory / _EMBEDDING_KIND_MARKER).write_text(kind, encoding="utf-8")


def _has_persisted_collection(persist_directory: Path) -> bool:
    """Check whether a Chroma collection already exists on disk."""
    if not persist_directory.exists():
        return False
    # Chroma's sqlite-backed persistence writes a chroma.sqlite3 file at the
    # root of the persist directory once a collection has data.
    return (persist_directory / "chroma.sqlite3").exists()


@lru_cache(maxsize=1)
def get_vector_store(
    persist_directory: str = str(PERSIST_DIRECTORY),
    docs_dir: str = str(DOCS_DIR),
):
    """
    Return a ready-to-query Chroma vector store, building it from scratch
    only if no valid persisted collection already exists.

    Cached with `lru_cache` so repeated calls within the same process (e.g.
    across Streamlit reruns) reuse the same in-memory client instead of
    re-opening the database every time.

    Args:
        persist_directory: Directory where the Chroma collection is/will be
            persisted.
        docs_dir: Directory to (re)index documents from, if a rebuild is
            needed.

    Returns:
        A `langchain_chroma.Chroma` vector store instance.
    """
    from langchain_chroma import Chroma

    persist_path = Path(persist_directory)
    embeddings = get_embeddings()
    current_kind = embedding_kind()

    needs_rebuild = not _has_persisted_collection(persist_path) or _existing_store_is_stale(
        persist_path, current_kind
    )

    if not needs_rebuild:
        return Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(persist_path),
        )

    # (Re)build the index from source documents.
    documents = load_documents(Path(docs_dir))
    chunks = _chunk_documents(documents)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(persist_path),
    )
    _write_embedding_kind_marker(persist_path, current_kind)
    return vector_store


def rebuild_vector_store(
    persist_directory: str = str(PERSIST_DIRECTORY),
    docs_dir: str = str(DOCS_DIR),
):
    """
    Force a full rebuild of the vector store (e.g. after adding new
    documents to `docs/`), bypassing the persisted-collection check and the
    in-process cache.

    Args:
        persist_directory: Directory where the Chroma collection is/will be
            persisted.
        docs_dir: Directory to index documents from.

    Returns:
        The freshly rebuilt `langchain_chroma.Chroma` vector store instance.
    """
    import shutil

    persist_path = Path(persist_directory)
    if persist_path.exists():
        shutil.rmtree(persist_path)

    get_vector_store.cache_clear()
    return get_vector_store(persist_directory=persist_directory, docs_dir=docs_dir)
