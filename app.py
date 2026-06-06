"""
app.py
------
Domain-Specific RAG Chatbot — Streamlit front-end.

Run with:
    streamlit run app.py
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import streamlit as st
from dotenv import load_dotenv

# Make sure the project root is on sys.path so `src.*` imports work
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import (
    check_api_key,
    check_vectorstore_exists,
    count_pdfs,
    format_source_info,
    ensure_directories,
    score_to_emoji,
    format_metric_card,
    get_timestamp,
)

load_dotenv()
ensure_directories()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Page configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Domain RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ---- Google Font ---- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ---- Layout ---- */
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }

    /* ---- Header ---- */
    .rag-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid #334155;
        position: relative;
        overflow: hidden;
    }
    .rag-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 60% 40%, rgba(99,102,241,0.08) 0%, transparent 60%);
        pointer-events: none;
    }
    .rag-header h1 {
        color: #f8fafc;
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .rag-header p {
        color: #94a3b8;
        font-size: 0.92rem;
        margin: 0;
    }
    .rag-badge {
        display: inline-block;
        background: rgba(99,102,241,0.2);
        color: #a5b4fc;
        border: 1px solid rgba(99,102,241,0.4);
        border-radius: 6px;
        padding: 2px 10px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }

    /* ---- Chat bubbles ---- */
    .chat-bubble {
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
        font-size: 0.93rem;
        line-height: 1.6;
    }
    .chat-user {
        background: #1e293b;
        border: 1px solid #334155;
        border-left: 3px solid #6366f1;
        color: #e2e8f0;
    }
    .chat-assistant {
        background: #0f1f33;
        border: 1px solid #1e3a5f;
        border-left: 3px solid #22d3ee;
        color: #e2e8f0;
    }
    .chat-label {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
        color: #64748b;
    }
    .user-label  { color: #818cf8; }
    .asst-label  { color: #67e8f9; }

    /* ---- Source cards ---- */
    .source-card {
        background: #1a2744;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.82rem;
        color: #94a3b8;
    }
    .source-card strong { color: #7dd3fc; }
    .source-card code {
        font-family: 'JetBrains Mono', monospace;
        background: rgba(99,102,241,0.15);
        border-radius: 4px;
        padding: 1px 5px;
        font-size: 0.78rem;
        color: #a5b4fc;
    }

    /* ---- Metric pills ---- */
    .metric-row { display: flex; gap: 0.6rem; flex-wrap: wrap; margin-top: 0.5rem; }
    .metric-pill {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.78rem;
        font-weight: 500;
        color: #cbd5e1;
        font-family: 'JetBrains Mono', monospace;
    }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: #0a1628;
        border-right: 1px solid #1e293b;
    }
    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.88rem;
    }

    /* ---- Status banner ---- */
    .status-ok   { background: rgba(34,197,94,0.1);  border: 1px solid rgba(34,197,94,0.3);  border-radius: 8px; padding: 0.5rem 0.9rem; color: #4ade80; font-size: 0.83rem; }
    .status-warn { background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.3); border-radius: 8px; padding: 0.5rem 0.9rem; color: #fbbf24; font-size: 0.83rem; }
    .status-err  { background: rgba(239,68,68,0.1);  border: 1px solid rgba(239,68,68,0.3);  border-radius: 8px; padding: 0.5rem 0.9rem; color: #f87171; font-size: 0.83rem; }

    /* ---- Input ---- */
    .stTextInput > div > div > input {
        background: #0f1f33;
        border: 1px solid #334155;
        border-radius: 10px;
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }

    /* ---- Divider ---- */
    hr { border-color: #1e293b; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state ──────────────────────────────────────────────────────────────
if "chat_history"  not in st.session_state: st.session_state.chat_history  = []
if "vectorstore"   not in st.session_state: st.session_state.vectorstore   = None
if "rag_chain"     not in st.session_state: st.session_state.rag_chain     = None
if "kb_built"      not in st.session_state: st.session_state.kb_built      = False
if "last_sources"  not in st.session_state: st.session_state.last_sources  = []
if "last_chunks"   not in st.session_state: st.session_state.last_chunks   = []
if "eval_results"  not in st.session_state: st.session_state.eval_results  = None


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.divider()

    # ── API key status ─────────────────────────────────────────────────────────
    if check_api_key():
        st.markdown('<div class="status-ok">✅ Groq API key detected</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-err">❌ GROQ_API_KEY not set</div>', unsafe_allow_html=True)
        st.caption("Add `GROQ_API_KEY=sk-…` to your `.env` file and restart.")

    st.markdown("### 🤖 Model Settings")

    from src.chatbot import get_available_models
    model_name = st.selectbox(
        "LLM Model",
        get_available_models(),
        index=0,
        help="Groq-hosted model to use for answer generation.",
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
    top_k       = st.slider("Retrieved Chunks (Top-K)", 1, 10, 8)

    st.divider()
    st.markdown("### 📚 Knowledge Base")

    pdf_count = count_pdfs("data/documents")
    vs_exists = check_vectorstore_exists()

    col_a, col_b = st.columns(2)
    col_a.metric("PDFs found", pdf_count)
    col_b.metric("Index ready", "Yes" if vs_exists else "No")

    if pdf_count == 0:
        st.markdown('<div class="status-warn">⚠️ Place PDF files in <code>data/documents/</code> first.</div>', unsafe_allow_html=True)

    build_clicked = st.button(
        "🔨 Build Knowledge Base",
        disabled=(pdf_count == 0),
        type="primary",
    )

    # Auto-load existing index on startup if available
    if vs_exists and not st.session_state.kb_built:
        loaded = False
        with st.spinner("📂 Auto-loading knowledge base..."):
            try:
                from src.ingest   import load_existing_vectorstore
                from src.chatbot  import build_rag_chain

                vs    = load_existing_vectorstore()
                chain = build_rag_chain(vs, top_k=top_k, model_name=model_name, temperature=temperature)

                st.session_state.vectorstore = vs
                st.session_state.rag_chain   = chain
                st.session_state.kb_built    = True
                loaded = True
            except Exception as exc:
                st.error(f"❌ Auto-load failed: {exc}")
        if loaded:
            st.rerun()

    st.divider()
    st.markdown("### 🧪 Evaluation")

    eval_questions_raw = st.text_area(
        "Sample Questions (one per line)",
        height=100,
        placeholder="What is the main topic of document X?\nDescribe the methodology …",
    )
    eval_gt_raw = st.text_area(
        "Ground Truths (matching order)",
        height=100,
        placeholder="The document covers …\nThe methodology uses …",
    )
    run_eval = st.button(
        "▶️ Run RAGAS Evaluation",
        disabled=(not st.session_state.kb_built),
    )

    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# BUILD KNOWLEDGE BASE
# ══════════════════════════════════════════════════════════════════════════════

if build_clicked:
    with st.spinner("⚙️ Building knowledge base … this may take a few minutes."):
        try:
            from src.ingest import ingest_documents
            from src.chatbot import build_rag_chain

            vs, num_chunks = ingest_documents("data/documents")
            chain = build_rag_chain(vs, top_k=top_k, model_name=model_name, temperature=temperature)

            st.session_state.vectorstore = vs
            st.session_state.rag_chain   = chain
            st.session_state.kb_built    = True

            st.success(f"✅ Knowledge base built! {num_chunks} chunks indexed from {pdf_count} PDF(s).")
        except Exception as exc:
            st.error(f"❌ Build failed: {exc}")
            logger.error("Build failed: %s", exc, exc_info=True)



# ══════════════════════════════════════════════════════════════════════════════
# RAGAS EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

if run_eval and st.session_state.kb_built:
    q_lines  = [q.strip() for q in eval_questions_raw.splitlines() if q.strip()]
    gt_lines = [g.strip() for g in eval_gt_raw.splitlines()         if g.strip()]

    if not q_lines:
        st.sidebar.warning("Enter at least one sample question.")
    else:
        # Pad ground truths if fewer than questions
        while len(gt_lines) < len(q_lines):
            gt_lines.append("")

        sample_qa = [{"question": q, "ground_truth": g} for q, g in zip(q_lines, gt_lines)]

        with st.spinner("🧪 Running RAGAS evaluation … (may take several minutes)"):
            try:
                from src.evaluator import evaluate_sample_questions

                results = evaluate_sample_questions(
                    rag_chain=st.session_state.rag_chain,
                    sample_qa=sample_qa,
                    vectorstore=st.session_state.vectorstore,
                )
                st.session_state.eval_results = results
                st.sidebar.success("✅ Evaluation complete!")
            except Exception as exc:
                st.sidebar.error(f"Evaluation failed: {exc}")
                logger.error("Evaluation error: %s", exc, exc_info=True)


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <div class="rag-header">
        <div class="rag-badge">RAG · FAISS · Groq · LangChain</div>
        <h1>🧠 Domain RAG Chatbot</h1>
        <p>Retrieval-Augmented Generation over your private document collection.
           Answers are grounded exclusively in your uploaded PDFs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# STATUS ROW
# ══════════════════════════════════════════════════════════════════════════════

s_col1, s_col2, s_col3, s_col4 = st.columns(4)
s_col1.metric("📄 PDFs Indexed",  pdf_count)
s_col2.metric("🗄️ Vector Index",  "Ready" if check_vectorstore_exists() else "Not built")
s_col3.metric("🔑 API Key",       "Set" if check_api_key() else "Missing")
s_col4.metric("💬 Chat Turns",    len(st.session_state.chat_history) // 2)

st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# CHAT INTERFACE
# ══════════════════════════════════════════════════════════════════════════════

left_col, right_col = st.columns([2, 1], gap="large")

with left_col:
    st.markdown("### 💬 Chat")

    # ── Render history ─────────────────────────────────────────────────────────
    for turn in st.session_state.chat_history:
        if turn["role"] == "user":
            st.markdown(
                f'<div class="chat-bubble chat-user">'
                f'<div class="chat-label user-label">👤 You</div>'
                f'{turn["content"]}'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-bubble chat-assistant">'
                f'<div class="chat-label asst-label">🤖 Assistant</div>'
                f'{turn["content"]}'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Input ──────────────────────────────────────────────────────────────────
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Ask a question …",
            placeholder="e.g. What are the key findings in the annual report?",
            label_visibility="collapsed",
        )
        submit_btn = st.form_submit_button("Send ➤", type="primary")

    if submit_btn and user_input.strip():
        if not st.session_state.kb_built:
            st.warning("⚠️ Please build or load the knowledge base first (sidebar).")
        elif not check_api_key():
            st.error("❌ GROQ_API_KEY is not set. Update your .env file.")
        else:
            # Re-build chain with latest sidebar settings (model may have changed)
            try:
                from src.chatbot import build_rag_chain, query_rag_chain
                chain = build_rag_chain(
                    st.session_state.vectorstore,
                    top_k=top_k,
                    model_name=model_name,
                    temperature=temperature,
                )
                st.session_state.rag_chain = chain
            except Exception as exc:
                st.error(f"Chain rebuild failed: {exc}")
                chain = None

            if chain:
                with st.spinner("🔍 Retrieving context and generating answer …"):
                    from src.chatbot   import query_rag_chain
                    from src.retriever import retrieve_relevant_chunks

                    response = query_rag_chain(chain, user_input)
                    answer   = response["answer"]
                    src_docs = response["source_documents"]

                    # Save retrieval details for right panel
                    chunks = retrieve_relevant_chunks(
                        st.session_state.vectorstore, user_input, top_k=top_k
                    )
                    st.session_state.last_sources = format_source_info(src_docs)
                    st.session_state.last_chunks  = chunks

                # Append to history
                st.session_state.chat_history.append({"role": "user",      "content": user_input})
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# RIGHT PANEL – Sources + Retrieval Details (Tabbed UI)
# ══════════════════════════════════════════════════════════════════════════════

with right_col:
    st.markdown("### 🔍 Inspection Panel")

    tab_sources, tab_chunks, tab_eval = st.tabs([
        "📄 Sources",
        "🧩 Similarity Chunks",
        "📊 Ragas Eval"
    ])

    with tab_sources:
        if st.session_state.last_sources:
            for src in st.session_state.last_sources:
                st.markdown(
                    f'<div class="source-card">'
                    f'<strong>📄 {src["source"]}</strong> &nbsp; '
                    f'<code>page {src["page"]}</code><br/>'
                    f'<span style="color:#64748b;font-style:italic;">{src["preview"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div style="color:#475569;font-size:0.85rem;padding:1rem 0;">'
                'Retrieved source documents will appear here after your first question.'
                '</div>',
                unsafe_allow_html=True,
            )

    with tab_chunks:
        if st.session_state.last_chunks:
            for i, chunk in enumerate(st.session_state.last_chunks, 1):
                with st.expander(f"Chunk {i} · {chunk['source']} · score {chunk['score']:.4f}"):
                    st.markdown(f"**Source:** `{chunk['source']}`  |  **Page:** {int(chunk['page'])+1}")
                    st.markdown(f"**Similarity score:** `{chunk['score']:.6f}`")
                    st.caption(chunk["content"][:600] + ("…" if len(chunk["content"]) > 600 else ""))
        else:
            st.markdown(
                '<div style="color:#475569;font-size:0.85rem;padding:1rem 0;">'
                'Retrieved similarity chunks will appear here after your first question.'
                '</div>',
                unsafe_allow_html=True,
            )

    with tab_eval:
        if st.session_state.eval_results:
            results = st.session_state.eval_results
            if "error" in results:
                st.error(f"Evaluation error: {results['error']}")
            elif "overall_scores" in results:
                scores = results["overall_scores"]
                
                # Show key metrics beautifully in columns
                cols = st.columns(2)
                for idx, (metric, value) in enumerate(scores.items()):
                    col_to_use = cols[idx % 2]
                    emoji = score_to_emoji(value)
                    col_to_use.metric(
                        label=metric.replace('_', ' ').title(),
                        value=f"{value:.4f}",
                        delta=emoji,
                        delta_color="off"
                    )

                if "per_question_df" in results:
                    st.divider()
                    with st.expander("📋 Per-question breakdown"):
                        st.dataframe(results["per_question_df"], use_container_width=True)

                    # Download button
                    csv_bytes = results["per_question_df"].to_csv(index=False).encode()
                    st.download_button(
                        "⬇️ Download CSV",
                        data=csv_bytes,
                        file_name=f"ragas_results_{get_timestamp()}.csv",
                        mime="text/csv",
                        key="download_eval_csv_tab"
                    )
        else:
            st.markdown(
                '<div style="color:#475569;font-size:0.85rem;padding:1rem 0;">'
                'Run a RAGAS evaluation in the sidebar to view pipeline metrics here.'
                '</div>',
                unsafe_allow_html=True,
            )



# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════

st.divider()
st.markdown(
    '<div style="text-align:center;color:#334155;font-size:0.78rem;">'
    'Domain RAG Chatbot &nbsp;·&nbsp; Powered by LangChain · Groq · FAISS · RAGAS'
    '</div>',
    unsafe_allow_html=True,
)
