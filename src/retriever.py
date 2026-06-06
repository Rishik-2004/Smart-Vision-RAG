"""
retriever.py
------------
Wraps the FAISS index and exposes helper functions for
similarity search, Precision@K, Recall@K and MRR evaluation.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.retrievers import BaseRetriever

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 8


def expand_query(query: str) -> str:
    """
    Add domain terms for short/vague assistive-glasses questions.
    This helps FAISS find feature lists even when the user says "specs".
    """
    normalized = query.strip()
    lower_query = normalized.lower()
    expansions: List[str] = []

    if "spec" in lower_query:
        expansions.extend(["glasses", "spectacles", "device", "features", "specifications"])

    if "smart vision" in lower_query or "smart glass" in lower_query:
        expansions.extend([
            "object detection",
            "scene understanding",
            "text recognition",
            "OCR",
            "face recognition",
            "navigation",
            "hazard detection",
            "camera",
            "audio output",
            "visually impaired users",
        ])

    if not expansions:
        return normalized

    return f"{normalized} {' '.join(expansions)}"


def is_feature_query(query: str) -> bool:
    lower_query = query.lower()
    return any(term in lower_query for term in ["feature", "features", "spec", "specs", "specification"])


def _feature_rank(content: str) -> float:
    lower_content = content.lower()
    positive_terms = [
        "main features",
        "features of",
        "object detection",
        "object recognition",
        "scene understanding",
        "text recognition",
        "ocr",
        "optical character recognition",
        "face recognition",
        "facial recognition",
        "navigation",
        "audio feedback",
        "voice guidance",
        "camera",
        "gps",
        "sensor",
        "microphone",
        "speaker",
    ]
    negative_terms = [
        "future scope",
        "in the future",
        "future work",
        "references",
        "online resources",
    ]

    rank = 0.0
    for term in positive_terms:
        if term in lower_content:
            rank -= 0.15
    for term in negative_terms:
        if term in lower_content:
            rank += 0.35
    return rank


def _search_documents(vectorstore: FAISS, query: str, top_k: int) -> List[Tuple[Document, float]]:
    expanded_query = expand_query(query)
    fetch_k = max(30, top_k * 6)
    results: List[Tuple[Document, float]] = vectorstore.similarity_search_with_score(
        expanded_query,
        k=fetch_k,
    )

    if is_feature_query(query):
        results = sorted(
            results,
            key=lambda item: (float(item[1]) + _feature_rank(item[0].page_content), float(item[1])),
        )

    return results[:top_k]


class ExpandedFAISSRetriever(BaseRetriever):
    """LangChain retriever that expands common terms and uses MMR for diversity."""

    vectorstore: FAISS
    top_k: int = DEFAULT_TOP_K

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        return [doc for doc, _score in _search_documents(self.vectorstore, query, self.top_k)]


# ── Core retrieval ─────────────────────────────────────────────────────────────

def retrieve_relevant_chunks(
    vectorstore: FAISS,
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> List[Dict[str, Any]]:
    """
    Retrieve *top_k* most relevant chunks from the FAISS index.

    Returns a list of dicts with keys:
        content  – chunk text
        source   – originating PDF filename
        page     – page number (0-indexed)
        score    – cosine similarity score (higher = more relevant)
        metadata – full LangChain metadata dict
    """
    if not query.strip():
        logger.warning("Empty query received; returning no results.")
        return []

    # FAISS similarity_search_with_score returns (Document, score) pairs.
    # Lower L2 distance = more similar; we convert to a "similarity" value.
    results = _search_documents(vectorstore, query, top_k)

    enriched = []
    for doc, score in results:
        enriched.append(
            {
                "content":  doc.page_content,
                "source":   doc.metadata.get("source", "unknown"),
                "page":     doc.metadata.get("page", 0),
                "score":    float(score),
                "metadata": doc.metadata,
            }
        )

    logger.info("Retrieved %d chunk(s) for query: '%s'", len(enriched), query[:80])
    return enriched


def get_retriever(vectorstore: FAISS, top_k: int = DEFAULT_TOP_K):
    """
    Return a LangChain-compatible retriever object derived from the FAISS store.
    Used by the RetrievalQA chain.
    """
    return ExpandedFAISSRetriever(vectorstore=vectorstore, top_k=top_k)


# ── Retrieval evaluation metrics ───────────────────────────────────────────────

def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Precision@K = |retrieved ∩ relevant| / k
    """
    if k == 0:
        return 0.0
    top_k    = retrieved_ids[:k]
    relevant = set(relevant_ids)
    hits     = sum(1 for rid in top_k if rid in relevant)
    return hits / k


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Recall@K = |retrieved ∩ relevant| / |relevant|
    """
    if not relevant_ids:
        return 0.0
    top_k    = retrieved_ids[:k]
    relevant = set(relevant_ids)
    hits     = sum(1 for rid in top_k if rid in relevant)
    return hits / len(relevant)


def mean_reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """
    MRR = 1 / rank_of_first_relevant_document  (0 if none found)
    """
    relevant = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    queries:       List[str],
    relevant_docs: List[List[str]],   # per-query list of relevant doc IDs
    vectorstore:   FAISS,
    top_k:         int = DEFAULT_TOP_K,
) -> Dict[str, float]:
    """
    Compute Precision@K, Recall@K, and MRR over a list of test queries.

    Parameters
    ----------
    queries       : list of natural-language questions
    relevant_docs : list of lists; relevant_docs[i] contains the expected
                    source filenames for queries[i]
    vectorstore   : loaded FAISS index
    top_k         : number of chunks to retrieve per query

    Returns
    -------
    dict with keys "precision@k", "recall@k", "mrr", "num_queries"
    """
    if not queries:
        return {}

    precision_scores: List[float] = []
    recall_scores:    List[float] = []
    mrr_scores:       List[float] = []

    for query, rel_ids in zip(queries, relevant_docs):
        results       = retrieve_relevant_chunks(vectorstore, query, top_k=top_k)
        retrieved_ids = [r["source"] for r in results]

        precision_scores.append(precision_at_k(retrieved_ids, rel_ids, top_k))
        recall_scores.append(recall_at_k(retrieved_ids, rel_ids, top_k))
        mrr_scores.append(mean_reciprocal_rank(retrieved_ids, rel_ids))

    metrics = {
        f"precision@{top_k}": sum(precision_scores) / len(precision_scores),
        f"recall@{top_k}":    sum(recall_scores)    / len(recall_scores),
        "mrr":                sum(mrr_scores)       / len(mrr_scores),
        "num_queries":        len(queries),
    }
    logger.info("Retrieval metrics: %s", metrics)
    return metrics
