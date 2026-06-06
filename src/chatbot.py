"""
chatbot.py
----------
Builds the LangChain RetrievalQA chain backed by Groq LLM
and our FAISS vector store.
"""

import os
import logging
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_core.prompts.prompt import PromptTemplate
from langchain_community.vectorstores import FAISS

from src.retriever import get_retriever

load_dotenv()
logger = logging.getLogger(__name__)

# ── LLM configuration ──────────────────────────────────────────────────────────
DEFAULT_MODEL       = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS  = 1024

# ── Prompt ─────────────────────────────────────────────────────────────────────
RAG_PROMPT_TEMPLATE = """You are a knowledgeable assistant that answers questions
strictly based on the provided context. Be precise, helpful, and concise.

Context:
{context}

Question: {question}

Instructions:
- Answer ONLY using information from the context above.
- If the answer is not present in the context, respond with:
  "I'm sorry, but the answer to this question is not available in the provided knowledge base."
- Do not make up or infer information beyond what is explicitly stated.
- Cite which document the information comes from when possible.
- For questions about features, specs, components, or capabilities, synthesize the most relevant feature-focused context into a concise bullet list.
- Treat "future scope", "future work", references, and online-resource lists as lower priority unless the user specifically asks about future improvements or resources.
- Format your response clearly and professionally.

Answer:"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


# ── Builder ────────────────────────────────────────────────────────────────────

def build_rag_chain(
    vectorstore:  FAISS,
    top_k:        int = 5,
    model_name:   str = DEFAULT_MODEL,
    temperature:  float = DEFAULT_TEMPERATURE,
    max_tokens:   int = DEFAULT_MAX_TOKENS,
) -> RetrievalQA:
    """
    Construct and return a RetrievalQA chain using Groq + FAISS.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY not set. Add it to your .env file."
        )

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    retriever = get_retriever(vectorstore, top_k=top_k)

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )

    logger.info(
        "RAG chain built (model=%s, top_k=%d, temperature=%.2f)",
        model_name, top_k, temperature,
    )
    return chain


# ── Query interface ────────────────────────────────────────────────────────────

def query_rag_chain(
    chain: RetrievalQA,
    question: str,
) -> Dict[str, Any]:
    """
    Run the RAG chain for a single *question*.

    Returns
    -------
    dict with:
        answer          – generated answer text
        source_documents – list of LangChain Document objects used as context
        sources         – deduplicated list of source filenames
    """
    if not question.strip():
        return {
            "answer": "Please enter a valid question.",
            "source_documents": [],
            "sources": [],
        }

    try:
        result = chain.invoke({"query": question})

        answer   = result.get("result", "No answer generated.")
        src_docs = result.get("source_documents", [])
        sources  = list({doc.metadata.get("source", "unknown") for doc in src_docs})

        logger.info("Answer generated for: '%s'", question[:80])
        return {
            "answer":           answer,
            "source_documents": src_docs,
            "sources":          sources,
        }

    except Exception as exc:
        logger.error("Error querying RAG chain: %s", exc)
        return {
            "answer":           f"An error occurred while generating the answer: {exc}",
            "source_documents": [],
            "sources":          [],
        }


def get_available_models() -> List[str]:
    """List of Groq-hosted models the user can choose from."""
    return [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "llama3-70b-8192",
        "llama3-8b-8192",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
    ]
