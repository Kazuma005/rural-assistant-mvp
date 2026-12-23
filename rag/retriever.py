"""
rag/retriever.py

Thin retrieval layer on top of the persisted Chroma vector store. This is
the only module the rest of the app (tools, agent, UI) should need to talk
to for retrieval - it hides the underlying vector store's specific API.

Default top-k: 4 chunks. This is small enough to keep the LLM's context
focused and cheap, but large enough to usually cover a scheme's relevant
section (eligibility, benefits, documents, or process) even if it's split
across two adjacent chunks.
"""

from __future__ import annotations

from typing import Any, Dict, List

from rag.vector_store import get_vector_store

DEFAULT_TOP_K: int = 4


def get_retriever(k: int = DEFAULT_TOP_K):
    """
    Return a LangChain retriever (the standard `.invoke(query) -> list[Document]`
    interface) backed by the persisted vector store.

    Useful if a future chain (e.g. a LangGraph node or an LCEL pipeline)
    wants a retriever object directly rather than the score-annotated
    results from `search_documents`.

    Args:
        k: Number of top chunks to retrieve.

    Returns:
        A retriever exposing `.invoke(query)`.
    """
    vector_store = get_vector_store()
    return vector_store.as_retriever(search_kwargs={"k": k})


def search_documents(query: str, k: int = DEFAULT_TOP_K) -> List[Dict[str, Any]]:
    """
    Retrieve the top-k most relevant chunks for a query, with similarity
    scores and source document names attached, for both LLM consumption
    and UI display ("Retrieved Context" panel).

    Args:
        query: The natural-language question to search for.
        k: Number of top chunks to retrieve.

    Returns:
        A list of dicts, each shaped as:
            {
                "source": "pm_kisan.txt",
                "score": 0.8421,       # similarity, higher = more relevant
                "content": "...chunk text...",
            }
        ordered from most to least relevant.
    """
    vector_store = get_vector_store()

    # `similarity_search_with_relevance_scores` normalizes scores to a
    # 0-1 "higher is better" scale across supported distance metrics,
    # which is friendlier to show in a UI than raw distance values.
    try:
        results = vector_store.similarity_search_with_relevance_scores(query, k=k)
    except Exception:
        # Fall back to raw distance-based scoring if relevance-score
        # normalization isn't available for the configured distance metric.
        results = vector_store.similarity_search_with_score(query, k=k)

    retrieved: List[Dict[str, Any]] = []
    for document, score in results:
        retrieved.append(
            {
                "source": document.metadata.get("source", "unknown"),
                "score": round(float(score), 4),
                "content": document.page_content,
            }
        )
    return retrieved
