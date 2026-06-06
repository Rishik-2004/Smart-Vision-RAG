"""
utils.py
--------
Shared utility functions used across the project.
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


# ── Environment helpers ────────────────────────────────────────────────────────

def check_api_key() -> bool:
    """Return True if GROQ_API_KEY is set and non-empty."""
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def check_vectorstore_exists(vectorstore_path: str = "vectorstore") -> bool:
    """Return True if a FAISS index already exists on disk."""
    index_file = Path(vectorstore_path) / "index.faiss"
    return index_file.exists()


def count_pdfs(docs_dir: str = "data/documents") -> int:
    """Count PDF files in *docs_dir* (recursive)."""
    path = Path(docs_dir)
    if not path.exists():
        return 0
    return len(list(path.rglob("*.pdf")))


# ── Text helpers ───────────────────────────────────────────────────────────────

def truncate_text(text: str, max_chars: int = 500) -> str:
    """Truncate *text* to *max_chars* and append '…' if needed."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " …"


def clean_text(text: str) -> str:
    """Basic whitespace / encoding cleanup for display."""
    text = re.sub(r"\s+", " ", text)         # collapse whitespace
    text = text.encode("ascii", "ignore").decode("ascii")  # strip non-ASCII
    return text.strip()


def format_source_info(source_docs: List[Any]) -> List[Dict[str, str]]:
    """
    Convert a list of LangChain Document objects into display-friendly dicts.

    Returns list of dicts with keys: source, page, preview.
    """
    formatted = []
    seen = set()
    for doc in source_docs:
        src   = doc.metadata.get("source", "unknown")
        page  = doc.metadata.get("page",   0)
        key   = f"{src}::{page}"
        if key in seen:
            continue
        seen.add(key)
        formatted.append(
            {
                "source":  src,
                "page":    str(int(page) + 1),      # 1-indexed for display
                "preview": truncate_text(doc.page_content, 300),
            }
        )
    return formatted


# ── Chat history helpers ───────────────────────────────────────────────────────

def format_chat_history(history: List[Dict[str, str]]) -> str:
    """Render chat history as a plain-text string (for logging / export)."""
    lines = []
    for turn in history:
        role    = turn.get("role", "user").capitalize()
        content = turn.get("content", "")
        lines.append(f"[{role}] {content}")
    return "\n".join(lines)


def get_timestamp() -> str:
    """ISO-8601 timestamp string suitable for filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ── Setup helpers ──────────────────────────────────────────────────────────────

def ensure_directories() -> None:
    """Create required project directories if they don't exist."""
    for d in ["data/documents", "vectorstore", "outputs"]:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info("Project directories verified.")


def get_env_template() -> str:
    """Return the content of a starter .env file."""
    return "GROQ_API_KEY=your_groq_api_key_here\n"


# ── Metric display ─────────────────────────────────────────────────────────────

def score_to_emoji(score: float) -> str:
    """Map a 0-1 score to a colour-coded emoji for Streamlit display."""
    if score >= 0.8:
        return "🟢"
    if score >= 0.5:
        return "🟡"
    return "🔴"


def format_metric_card(name: str, value: float) -> str:
    """Return a short markdown snippet for a metric card."""
    emoji = score_to_emoji(value)
    return f"{emoji} **{name}**: `{value:.3f}`"
