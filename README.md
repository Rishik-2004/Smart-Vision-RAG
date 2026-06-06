# 🧠 Domain-Specific RAG Chatbot

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that answers questions from your private PDF document collection — powered by **LangChain**, **Groq**, **FAISS**, and **Sentence Transformers**, with built-in quality evaluation via **RAGAS**.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI (app.py)                    │
│   Sidebar Config │  Chat Interface  │  Sources & Eval Panel     │
└──────────┬──────────────────┬───────────────────────────────────┘
           │                  │
    ┌──────▼──────┐    ┌──────▼──────────┐
    │  ingest.py  │    │   chatbot.py    │
    │  PyPDF load │    │  RetrievalQA   │
    │  Chunking   │    │  Groq LLM      │
    │  Embeddings │    └──────┬──────────┘
    │  FAISS idx  │           │
    └──────┬──────┘    ┌──────▼──────────┐
           │           │  retriever.py   │
    ┌──────▼──────┐    │  FAISS search  │
    │  vectorstore│◄───│  Top-K chunks  │
    │  (on disk)  │    │  P@K/R@K/MRR   │
    └─────────────┘    └─────────────────┘
                              │
                    ┌─────────▼──────────┐
                    │   evaluator.py     │
                    │  RAGAS metrics     │
                    │  Faithfulness      │
                    │  Answer Relevancy  │
                    │  Context Precision │
                    │  Context Recall    │
                    └────────────────────┘
```

---

## Tech Stack

| Component | Library |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain |
| LLM | Groq (`llama-3.3-70b-versatile`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | FAISS (CPU) |
| PDF Parsing | PyPDF |
| Evaluation | RAGAS |
| Data | HuggingFace Datasets + Pandas |

---

## Project Structure

```
domain-rag-chatbot/
│
├── app.py                  # Streamlit application entry point
├── requirements.txt        # Python dependencies
├── .env                    # API keys (never commit this)
│
├── data/
│   └── documents/          # ← Drop your PDF files here
│
├── vectorstore/            # FAISS index (auto-created)
│
├── src/
│   ├── __init__.py
│   ├── ingest.py           # PDF loading, chunking, embedding, FAISS indexing
│   ├── retriever.py        # Similarity search + Precision@K / Recall@K / MRR
│   ├── chatbot.py          # Groq LLM + RetrievalQA chain
│   ├── evaluator.py        # RAGAS evaluation pipeline
│   └── utils.py            # Shared helpers
│
├── outputs/
│   └── evaluation_results.csv  # Saved RAGAS scores
│
└── README.md
```

---

## Installation

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd domain-rag-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `faiss-cpu` is used by default. For GPU-accelerated FAISS replace it with `faiss-gpu` in `requirements.txt`.

---

## Environment Setup

### Get a free Groq API key

1. Visit [https://console.groq.com](https://console.groq.com) and sign up.
2. Navigate to **API Keys** → **Create API Key**.
3. Copy the key.

### Configure `.env`

```bash
# .env
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

---

## Running the Application

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Building the Vector Database

### Step 1 — Add PDF documents

Place any number of PDF files inside `data/documents/`:

```
data/documents/
├── annual_report_2023.pdf
├── product_manual_v2.pdf
├── research_paper.pdf
└── ...  (50+ files supported)
```

### Step 2 — Build the knowledge base

In the Streamlit sidebar, click **🔨 Build Knowledge Base**.

The system will:
1. Load all PDFs recursively from `data/documents/`
2. Split each page into ~1000-character chunks with 200-character overlap
3. Generate embeddings using `all-MiniLM-L6-v2`
4. Create and save a FAISS index to `vectorstore/`

**Alternatively**, run ingestion from the command line:

```python
from src.ingest import ingest_documents
vs, num_chunks = ingest_documents("data/documents")
print(f"Indexed {num_chunks} chunks")
```

---

## Asking Questions

Once the knowledge base is ready:

1. Type any question in the chat box.
2. The system retrieves the top-K most relevant document chunks.
3. Groq generates a grounded answer using only the retrieved context.
4. Source documents and retrieval scores are shown in the right panel.

If the answer is not present in your documents, the system will respond:

> *"I'm sorry, but the answer to this question is not available in the provided knowledge base."*

---

## Running Evaluation

### RAGAS Evaluation (via UI)

In the sidebar **Evaluation** panel:

1. Enter sample questions (one per line).
2. Enter matching ground-truth answers (one per line).
3. Click **▶️ Run RAGAS Evaluation**.

Metrics computed:

| Metric | Description |
|---|---|
| **Faithfulness** | Are all claims in the answer supported by the retrieved context? |
| **Answer Relevancy** | How relevant is the generated answer to the question? |
| **Context Precision** | What fraction of the retrieved context is actually useful? |
| **Context Recall** | Does the retrieved context cover the ground-truth answer? |

Results are saved to `outputs/evaluation_results.csv` and can be downloaded directly from the UI.

### Retrieval Metrics (programmatic)

```python
from src.retriever import evaluate_retrieval
from src.ingest import load_existing_vectorstore

vs = load_existing_vectorstore()

metrics = evaluate_retrieval(
    queries       = ["What is X?", "Explain Y"],
    relevant_docs = [["doc_a.pdf"], ["doc_b.pdf", "doc_c.pdf"]],
    vectorstore   = vs,
    top_k         = 5,
)
print(metrics)
# {'precision@5': 0.8, 'recall@5': 0.75, 'mrr': 0.9, 'num_queries': 2}
```

---

## Configuration Reference

| Setting | Default | Description |
|---|---|---|
| Model | `llama-3.3-70b-versatile` | Groq LLM model |
| Temperature | `0.1` | Lower = more deterministic |
| Top-K | `5` | Chunks retrieved per query |
| Chunk Size | `1000` | Characters per chunk |
| Chunk Overlap | `200` | Overlap between consecutive chunks |
| Embedding Model | `all-MiniLM-L6-v2` | Sentence Transformer model |

---

## Sample Screenshots

```
┌─────────────────────────────────────────────────────┐
│  ⚙️ Sidebar                                          │
│  ✅ Groq API key detected                            │
│  Model: llama-3.3-70b-versatile                      │
│  Temperature: 0.1 │ Top-K: 5                         │
│  PDFs found: 52   │ Index: Ready                     │
│  [🔨 Build Knowledge Base]                           │
└─────────────────────────────────────────────────────┘

┌──────────────────────────────┬──────────────────────┐
│  💬 Chat                     │  📎 Source Documents │
│                              │                      │
│  👤 You                      │  📄 report_2023.pdf  │
│  What are the Q3 results?    │  page 14             │
│                              │  "Revenue grew 23%…" │
│  🤖 Assistant                │                      │
│  According to the annual     │  📄 strategy.pdf     │
│  report (report_2023.pdf,    │  page 7              │
│  page 14), Q3 revenue grew   │  "Our Q3 strategy…"  │
│  23% year-over-year …        │                      │
│                              │  🔎 Retrieval Details│
│  [Ask a question…]  [Send ➤] │  Chunk 1 · score … │
└──────────────────────────────┴──────────────────────┘
```

---

## Future Improvements

- **Hybrid search** — combine BM25 keyword search with dense vector retrieval (reciprocal rank fusion)
- **Multi-modal support** — extract and embed tables, charts, and images from PDFs
- **Conversation memory** — maintain cross-turn context using LangChain `ConversationBufferMemory`
- **Re-ranking** — apply a cross-encoder re-ranker (e.g., `ms-marco-MiniLM`) on top of FAISS results
- **Document management UI** — upload, delete, and preview PDFs directly from Streamlit
- **Streaming responses** — stream tokens from Groq for a more responsive chat experience
- **Multi-user support** — per-session vector stores with authentication
- **Advanced chunking** — semantic chunking or document-structure-aware splitting
- **GPU acceleration** — `faiss-gpu` for large collections (>500k chunks)
- **Observability** — integrate LangSmith tracing for chain debugging

---

## License

MIT — feel free to use, adapt, and build on this project.
