"""
evaluator.py
------------
Evaluates the RAG pipeline using the RAGAS framework.

Metrics computed
----------------
- Faithfulness        – are claims in the answer supported by the context?
- Answer Relevancy    – how relevant is the answer to the question?
- Context Precision   – how much of the retrieved context is actually used?
- Context Recall      – does the retrieved context cover the ground truth?
"""

import os
import logging
import sys
import types
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
logger = logging.getLogger(__name__)

OUTPUTS_DIR = Path("outputs")
RESULTS_CSV = OUTPUTS_DIR / "evaluation_results.csv"


def _install_ragas_vertexai_compat_shim() -> None:
    """
    RAGAS imports ChatVertexAI eagerly, even when this app evaluates with Groq.
    Newer LangChain packages moved/removed that module, so provide a harmless
    placeholder to let RAGAS import.
    """
    module_name = "langchain_community.chat_models.vertexai"
    if module_name in sys.modules:
        return

    shim = types.ModuleType(module_name)

    class ChatVertexAI:  # pragma: no cover - only used to satisfy RAGAS import
        pass

    shim.ChatVertexAI = ChatVertexAI
    sys.modules[module_name] = shim


# ── RAGAS dataset helpers ──────────────────────────────────────────────────────

def build_ragas_dataset(
    questions:     List[str],
    answers:       List[str],
    contexts:      List[List[str]],
    ground_truths: List[str],
) -> "Dataset":                           # type: ignore[name-defined]
    """
    Package evaluation samples into a HuggingFace Dataset that RAGAS expects.

    Parameters
    ----------
    questions     : user questions
    answers       : RAG-generated answers
    contexts      : retrieved context chunks per question  (list of lists)
    ground_truths : reference / expected answers
    """
    from datasets import Dataset  # lazy import – only needed for evaluation

    data = {
        "question":     questions,
        "answer":       answers,
        "contexts":     contexts,
        "ground_truth": ground_truths,
    }
    return Dataset.from_dict(data)


# ── Core evaluation function ───────────────────────────────────────────────────

def run_ragas_evaluation(
    questions:     List[str],
    answers:       List[str],
    contexts:      List[List[str]],
    ground_truths: List[str],
    save_results:  bool = True,
) -> Dict[str, Any]:
    """
    Run RAGAS evaluation and optionally persist results to CSV.

    Returns
    -------
    dict with overall metric scores and a per-question DataFrame.
    """
    try:
        _install_ragas_vertexai_compat_shim()
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from src.ingest import get_embeddings
    except ImportError as exc:
        logger.error("RAGAS not installed: %s", exc)
        return {"error": str(exc)}

    logger.info("Running RAGAS evaluation on %d samples …", len(questions))

    dataset = build_ragas_dataset(questions, answers, contexts, ground_truths)

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    try:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return {"error": "GROQ_API_KEY not set. Add it to your .env file before running evaluation."}

        llm = ChatGroq(
            groq_api_key=api_key,
            model_name=os.getenv("GROQ_EVAL_MODEL", "llama-3.1-8b-instant"),
            temperature=0,
        )
        embeddings = get_embeddings()

        result = evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=embeddings)
        scores_df: pd.DataFrame = result.to_pandas()

        overall: Dict[str, float] = {
            "faithfulness":      float(scores_df["faithfulness"].mean()),
            "answer_relevancy":  float(scores_df["answer_relevancy"].mean()),
            "context_precision": float(scores_df["context_precision"].mean()),
            "context_recall":    float(scores_df["context_recall"].mean()),
        }

        if save_results:
            _save_results(scores_df)

        logger.info("RAGAS scores: %s", overall)
        return {"overall_scores": overall, "per_question_df": scores_df}

    except Exception as exc:
        logger.error("RAGAS evaluation failed: %s", exc)
        return {"error": str(exc)}


# ── Persistence ────────────────────────────────────────────────────────────────

def _save_results(df: pd.DataFrame) -> None:
    """Write the per-question results DataFrame to CSV."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_CSV, index=False)
    logger.info("Evaluation results saved to '%s'", RESULTS_CSV)


def load_previous_results() -> Optional[pd.DataFrame]:
    """Load a previously saved evaluation CSV (returns None if absent)."""
    if RESULTS_CSV.exists():
        return pd.read_csv(RESULTS_CSV)
    return None


# ── Convenience wrapper used by the Streamlit UI ───────────────────────────────

def evaluate_sample_questions(
    rag_chain,
    sample_qa: List[Dict[str, str]],
    vectorstore,
) -> Dict[str, Any]:
    """
    High-level helper that:
      1. Runs each sample question through the RAG chain.
      2. Collects answers + contexts.
      3. Calls run_ragas_evaluation.

    *sample_qa* is a list of dicts with keys ``question`` and ``ground_truth``.
    """
    from src.chatbot import query_rag_chain
    from src.retriever import retrieve_relevant_chunks

    questions:     List[str]       = []
    answers:       List[str]       = []
    contexts:      List[List[str]] = []
    ground_truths: List[str]       = []

    for item in sample_qa:
        q  = item["question"]
        gt = item.get("ground_truth", "")

        # Get answer from RAG chain
        response = query_rag_chain(rag_chain, q)
        answer   = response["answer"]

        # Get raw context strings
        chunks  = retrieve_relevant_chunks(vectorstore, q, top_k=5)
        ctx     = [c["content"] for c in chunks]

        questions.append(q)
        answers.append(answer)
        contexts.append(ctx)
        ground_truths.append(gt)

    return run_ragas_evaluation(questions, answers, contexts, ground_truths)
