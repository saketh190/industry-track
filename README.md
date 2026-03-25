# 🔍 Academic Research Detective

An AI-powered tool that reads research papers, understands them using RAG, and explains key concepts — using semantic chunking, local embeddings, FAISS vector search, and the Gemini API.

---

## 🏗️ Architecture

```
PDF Upload
   │
   ▼
pdf_reader.py  →  Extract full text
   │
   ▼
chunker.py     →  Semantic chunking (groups by topic similarity)
   │
   ▼
embedder.py    →  Embed chunks with sentence-transformers (cached to disk)
   │
   ▼
vector_store.py → FAISS index (fast vector search)
   │
   ▼
  [User query / analysis trigger]
   │
   ▼
  Retrieve top-K relevant chunks  ← saves Gemini tokens!
   │
   ▼
llm.py         →  Gemini API  →  Summary + Concepts + Explanations
   │
   ▼
memory.py      →  SQLite (papers + concepts tables)
   │
   ▼
app.py         →  Streamlit UI (Analyse · Ask · History)
```

---

## ⚙️ Setup

### 1. Prerequisites

- Python 3.10+
- Git (optional)

### 2. Create virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **First run**: `sentence-transformers` will download the `all-MiniLM-L6-v2` model (~80 MB) automatically. Subsequent runs use the cached model.

### 4. Get a free Gemini API key

1. Go to https://aistudio.google.com/app/apikey
2. Sign in with your Google Account
3. Click **Create API Key**
4. Copy the key — you'll paste it into the app

---

## 🚀 Run the App

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

---

## 📖 How to Use

### Tab 1 — 📄 Analyse Paper
1. Paste your Gemini API key in the field
2. Upload a research paper PDF
3. Click **Analyse Paper**
4. Watch the pipeline run step-by-step
5. Read the summary and concept cards

### Tab 2 — 💬 Ask a Question
- After analysing a paper, type any question about it
- The system retrieves relevant chunks and answers using Gemini

### Tab 3 — 📚 History
- Browse all previously analysed papers and their concepts

---

## 🧪 Smoke Tests (no API key needed)

```bash
python -c "from pdf_reader import extract_text; print('pdf_reader OK')"
python -c "from chunker import semantic_chunk; print(len(semantic_chunk('This is a test. ' * 50))); print('chunker OK')"
python -c "from embedder import embed; v=embed(['test']); print(v.shape); print('embedder OK')"
python -c "from memory import init_db,save_paper,get_all_papers; init_db(); save_paper('t.pdf','summary'); print(get_all_papers()); print('memory OK')"
```

---

## 📁 Project Structure

```
academic_research_detective/
├── app.py            ← Streamlit UI (3 tabs)
├── pdf_reader.py     ← PDF text + image extraction
├── chunker.py        ← Semantic chunking
├── embedder.py       ← sentence-transformers + disk cache
├── vector_store.py   ← FAISS index
├── llm.py            ← Gemini API calls
├── memory.py         ← SQLite persistence
├── requirements.txt
└── README.md

.cache/
├── embeddings/       ← Cached embedding .pkl files
└── faiss/            ← Persisted FAISS index
research_memory.db    ← SQLite database
```

---

## 📈 Future Roadmap

### Phase 2 — Image Understanding
- Add `image_reader.py` using **CLIP** (HuggingFace) for image embeddings
- Use **Gemini Vision** to describe figures and charts
- Store image embeddings alongside text in the vector store

### Phase 3 — RAG over Multiple Papers
- Load multiple PDFs into a shared FAISS index
- Cross-paper Q&A

### Phase 4 — Multi-Agent System
- **Planner agent** — decomposes complex research questions
- **Researcher agent** — retrieves and synthesises evidence
- **Explainer agent** — translates findings for the user

---

## 🔑 Token Efficiency

This system is designed to stay within Gemini's free tier:

| Approach | Tokens per call |
|---|---|
| Send full PDF | ~15,000 |
| Send top-8 chunks (this system) | ~1,500 |
| **Savings** | **~90%** |
