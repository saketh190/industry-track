"""
app.py
------
Streamlit UI for the Academic Research Detective.

Tabs:
  📄 Analyse  — upload a PDF, run the RAG pipeline, view results
  📚 History  — browse past analyses stored in SQLite
  💬 Ask      — ask a free-form question about the last analysed paper

Pipeline per upload:
  PDF → extract text → semantic chunk → embed (cached) → FAISS index
      → retrieve top-K chunks → Gemini summary + concepts + explanations
      → save to SQLite
"""

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

# Load .env so GOOGLE_API_KEY is available before the UI renders
load_dotenv()

from pdf_reader import extract_text
from chunker import semantic_chunk
from embedder import embed
from vector_store import VectorStore
from llm import generate_summary, extract_concepts, explain_concept, answer_question
from memory import init_db, save_paper, save_concepts, get_all_papers, get_concepts

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Academic Research Detective",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS styling ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0f1117; }

    /* hero banner */
    .hero {
        background: linear-gradient(135deg, #1a1f3a 0%, #0d1b2a 50%, #1a1f3a 100%);
        border: 1px solid rgba(99,102,241,0.3);
        border-radius: 16px;
        padding: 2.5rem 2rem;
        margin-bottom: 2rem;
        text-align: center;
    }
    .hero h1 { font-size: 2.4rem; font-weight: 700;
        background: linear-gradient(90deg, #818cf8, #c084fc);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .hero p  { color: #94a3b8; font-size: 1.05rem; margin-top: 0.5rem; }

    /* step badges */
    .step-badge {
        display: inline-block;
        background: linear-gradient(135deg, #312e81, #1e1b4b);
        border: 1px solid rgba(129,140,248,0.4);
        color: #a5b4fc;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 4px 4px 4px 0;
    }

    /* concept card */
    .concept-card {
        background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%);
        border: 1px solid rgba(99,102,241,0.25);
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 0.9rem;
        transition: border-color 0.2s;
    }
    .concept-card:hover { border-color: rgba(129,140,248,0.6); }
    .concept-name { font-weight: 600; color: #818cf8; font-size: 1rem; }
    .concept-explanation { color: #cbd5e1; font-size: 0.9rem; margin-top: 0.4rem; line-height: 1.6; }

    /* summary box */
    .summary-box {
        background: #1e293b;
        border-left: 4px solid #818cf8;
        border-radius: 0 12px 12px 0;
        padding: 1.4rem 1.6rem;
        color: #e2e8f0;
        line-height: 1.75;
        font-size: 0.95rem;
    }

    /* history card */
    .history-card {
        background: #1e293b;
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 0.8rem;
    }
    .history-title { color: #818cf8; font-weight: 600; }
    .history-date  { color: #64748b; font-size: 0.8rem; margin-top: 2px; }

    /* Streamlit tweaks */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    div[data-testid="stTab"] button { color: #94a3b8; }
    div[data-testid="stTab"] button[aria-selected="true"] { color: #818cf8; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── initialise DB ─────────────────────────────────────────────────────────────
init_db()

# ── session state ─────────────────────────────────────────────────────────────
if "store" not in st.session_state:
    store = VectorStore()
    loaded = store.load()  # try to restore a previously saved index
    st.session_state.store = store
    st.session_state.index_loaded_from_disk = loaded
if "last_paper_id" not in st.session_state:
    st.session_state.last_paper_id = None
if "last_filename" not in st.session_state:
    st.session_state.last_filename = None


# ── hero ──────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <h1>🔍 Academic Research Detective</h1>
        <p>Upload a research paper · Extract insights · Store knowledge</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── tabs ──────────────────────────────────────────────────────────────────────
tab_analyse, tab_ask, tab_history = st.tabs(
    ["📄 Analyse Paper", "💬 Ask a Question", "📚 History"]
)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — ANALYSE
# ═════════════════════════════════════════════════════════════════════════════
with tab_analyse:
    uploaded_file = st.file_uploader(
        "Upload a research paper PDF",
        type=["pdf"],
        help="Max file size: 200 MB (Streamlit default).",
    )

    if uploaded_file:
        if st.button("🚀 Analyse Paper", use_container_width=True):

            # ── pipeline ──────────────────────────────────────────────────
            progress = st.progress(0, text="Starting…")

            # Step 1 — Extract text
            progress.progress(10, text="📄 Extracting text from PDF…")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                full_text = extract_text(tmp_path)
            except Exception as e:
                st.error(f"PDF extraction failed: {e}")
                st.stop()

            # Step 2 — Semantic chunking
            progress.progress(25, text="✂️ Semantic chunking…")
            chunks = semantic_chunk(full_text)
            st.caption(f"🔢 {len(chunks)} semantic chunks created")

            # Step 3 — Embed all chunks (cached)
            progress.progress(40, text="🧠 Embedding chunks (cached)…")
            embeddings = embed(chunks)

            # Step 4 — Build FAISS index and save to disk
            progress.progress(55, text="🗂️ Building vector index…")
            store = VectorStore()
            store.build(chunks, embeddings)
            store.save()  # persist to .cache/faiss/
            st.session_state.store = store
            st.session_state.index_loaded_from_disk = False

            # Step 5 — Retrieve top chunks for generation
            progress.progress(65, text="🔍 Retrieving most relevant chunks…")
            # Use the first chunk as a broad query to get summary-relevant context
            query_emb = embeddings[0]
            top_chunks = store.search(query_emb, k=8)

            # Step 6 — Gemini generation
            progress.progress(75, text="✨ Generating summary with Gemini…")
            try:
                summary = generate_summary(top_chunks)
            except Exception as e:
                st.error(f"Gemini API error: {e}")
                st.stop()

            progress.progress(85, text="🔑 Extracting key concepts…")
            concepts_list = extract_concepts(top_chunks)

            progress.progress(90, text="📖 Explaining concepts…")
            concepts_dict: dict[str, str] = {}
            for concept in concepts_list:
                # Retrieve concept-specific context
                concept_emb = embed([concept])[0]
                concept_chunks = store.search(concept_emb, k=4)
                concepts_dict[concept] = explain_concept(concept, concept_chunks)

            # Step 7 — Persist to SQLite
            progress.progress(97, text="💾 Saving to memory…")
            paper_id = save_paper(uploaded_file.name, summary)
            save_concepts(paper_id, concepts_dict)
            st.session_state.last_paper_id = paper_id
            st.session_state.last_filename = uploaded_file.name

            progress.progress(100, text="✅ Done!")

            # ── results ───────────────────────────────────────────────────
            st.markdown("---")
            st.markdown("### 📝 Summary")
            st.markdown(f'<div class="summary-box">{summary}</div>', unsafe_allow_html=True)

            st.markdown("### 🔑 Key Concepts")
            for concept, explanation in concepts_dict.items():
                st.markdown(
                    f"""
                    <div class="concept-card">
                        <div class="concept-name">⚡ {concept}</div>
                        <div class="concept-explanation">{explanation}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.success(f"✅ Analysis saved! Paper ID: {paper_id}")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — ASK A QUESTION
# ═════════════════════════════════════════════════════════════════════════════
with tab_ask:
    st.markdown("### 💬 Ask a Question About the Paper")

    if not st.session_state.store.is_ready():
        st.info("📄 Analyse a paper first in the **Analyse Paper** tab — then come back here to ask questions.")
    else:
        st.caption(f"Asking about: **{st.session_state.get('last_filename', 'last uploaded paper')}**")
        question = st.text_input("Your question", placeholder="e.g. What dataset was used to evaluate the model?")

        if question:
            with st.spinner("Searching paper and generating answer…"):
                q_emb = embed([question])[0]
                relevant_chunks = st.session_state.store.search(q_emb, k=6)
                answer = answer_question(question, relevant_chunks)
            st.markdown(f'<div class="summary-box">{answer}</div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — HISTORY
# ═════════════════════════════════════════════════════════════════════════════
with tab_history:
    st.markdown("### 📚 Past Analyses")
    papers = get_all_papers()

    if not papers:
        st.info("No papers analysed yet. Go to **Analyse Paper** to get started.")
    else:
        for paper in papers:
            with st.expander(f"📄 {paper['filename']}  •  {paper['created_at'][:10]}"):
                st.markdown(f'<div class="summary-box">{paper["summary"]}</div>', unsafe_allow_html=True)
                concepts = get_concepts(paper["id"])
                if concepts:
                    st.markdown("**Key Concepts:**")
                    for c in concepts:
                        st.markdown(
                            f"""
                            <div class="concept-card">
                                <div class="concept-name">⚡ {c['name']}</div>
                                <div class="concept-explanation">{c['explanation']}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
