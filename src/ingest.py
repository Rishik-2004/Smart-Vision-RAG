"""
ingest.py
---------
Handles loading PDFs, chunking text, generating embeddings,
and storing them in a FAISS vector index.
"""

import os
import logging
from pathlib import Path
from typing import List, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
EMBEDDING_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE       = 1000
CHUNK_OVERLAP    = 200
VECTORSTORE_PATH = Path("vectorstore")


# ── Helpers ────────────────────────────────────────────────────────────────────

def clean_text(text: object) -> str:
    """
    Normalize PDF text into tokenizer-safe Unicode.
    Some PDFs extract lone UTF-16 surrogate characters that fast tokenizers reject.
    """
    cleaned = str(text or "")
    cleaned = cleaned.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    cleaned = "".join(
        ch if ch in "\n\r\t" or ord(ch) >= 32 else " "
        for ch in cleaned
        if not 0xD800 <= ord(ch) <= 0xDFFF
    )
    return " ".join(cleaned.split())

def load_pdfs(docs_dir: str) -> List[Document]:
    """
    Walk *docs_dir* and load every PDF found.
    Returns a flat list of LangChain Document objects.
    """
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    pdf_files = list(docs_path.rglob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF files found in {docs_dir}")

    logger.info("Found %d PDF file(s) in %s", len(pdf_files), docs_dir)

    all_docs: List[Document] = []
    for pdf_path in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_path))
            pages  = loader.load()
            # Attach a clean source filename so the UI can display it
            for page in pages:
                page.metadata["source"] = pdf_path.name
                page.page_content = clean_text(page.page_content)
            all_docs.extend(pages)
            logger.info("  Loaded '%s' → %d page(s)", pdf_path.name, len(pages))
        except Exception as exc:
            logger.warning("  Skipping '%s': %s", pdf_path.name, exc)

    text_docs = [doc for doc in all_docs if doc.page_content]
    if not text_docs:
        raise ValueError(
            "No extractable text found in the PDFs. Use text-based PDFs or OCR scanned/image-only PDFs first."
        )

    skipped = len(all_docs) - len(text_docs)
    if skipped:
        logger.warning("Skipped %d empty PDF page(s) with no extractable text.", skipped)

    logger.info("Total text pages loaded: %d", len(text_docs))
    return text_docs


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split raw pages into overlapping chunks suitable for embedding.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    chunks = [
        Document(page_content=clean_text(chunk.page_content), metadata=chunk.metadata)
        for chunk in chunks
        if clean_text(chunk.page_content)
    ]
    if not chunks:
        raise ValueError(
            "PDFs were loaded, but no text chunks were created. Check whether the PDFs contain extractable text."
        )
    logger.info("Split into %d chunks (size=%d, overlap=%d)",
                len(chunks), CHUNK_SIZE, CHUNK_OVERLAP)
    return chunks


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Return a cached HuggingFace embedding model instance.
    Downloads on first use, then reuses the local cache.
    """
    logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(chunks: List[Document], embeddings: HuggingFaceEmbeddings) -> FAISS:
    """
    Build a FAISS index from document chunks, persist it to disk, and return it.
    """
    valid_chunks = [
        Document(page_content=clean_text(chunk.page_content), metadata=chunk.metadata)
        for chunk in chunks
        if clean_text(chunk.page_content)
    ]
    if not valid_chunks:
        raise ValueError("No valid text chunks available for embedding.")

    logger.info("Building FAISS index from %d chunks …", len(valid_chunks))
    vectorstore = FAISS.from_documents(valid_chunks, embeddings)

    VECTORSTORE_PATH.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_PATH))
    logger.info("FAISS index saved to '%s'", VECTORSTORE_PATH)
    return vectorstore


def ingest_documents(docs_dir: str = "data/documents") -> Tuple[FAISS, int]:
    """
    End-to-end pipeline: load → split → embed → index.

    Returns
    -------
    vectorstore : FAISS
    num_chunks  : int   – total chunks indexed
    """
    documents  = load_pdfs(docs_dir)
    chunks     = split_documents(documents)
    embeddings = get_embeddings()
    vs         = build_vectorstore(chunks, embeddings)
    return vs, len(chunks)


def load_existing_vectorstore() -> FAISS:
    """
    Load a previously-built FAISS index from disk.
    Raises FileNotFoundError if the index does not exist yet.
    """
    index_file = VECTORSTORE_PATH / "index.faiss"
    if not index_file.exists():
        raise FileNotFoundError(
            "No vector store found. Please build the knowledge base first."
        )
    embeddings = get_embeddings()
    vs = FAISS.load_local(
        str(VECTORSTORE_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    logger.info("Loaded existing FAISS index from '%s'", VECTORSTORE_PATH)
    return vs
