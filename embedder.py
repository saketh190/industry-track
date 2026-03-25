"""
embedder.py
-----------
Local text embedding using sentence-transformers (all-MiniLM-L6-v2).

Key design decisions:
  1. Singleton model — loaded once, reused across all calls (saves time).
  2. Disk cache — embeddings are stored as .pkl files keyed by the MD5
     hash of the input texts. Re-processing the same PDF never re-runs
     the model.
"""

import hashlib
import logging
import os
import pickle
import warnings

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Load .env (picks up HF_TOKEN and GOOGLE_API_KEY)
load_dotenv()

# HF_TOKEN is read from the environment automatically by sentence-transformers
# No need to call login() — the env var alone is sufficient.
_hf_token = os.getenv("HF_TOKEN")

# ── configuration ────────────────────────────────────────────────────────────
MODEL_NAME = "all-MiniLM-L6-v2"
CACHE_DIR = ".cache/embeddings"

# ── singleton model ───────────────────────────────────────────────────────────
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Load the model once and reuse it."""
    global _model
    if _model is None:
        # Suppress noisy load-report logs from transformers + sentence_transformers
        import transformers
        transformers.logging.set_verbosity_error()
        logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
        warnings.filterwarnings("ignore", message=".*position_ids.*")
        _model = SentenceTransformer(MODEL_NAME, token=_hf_token)
    return _model


# ── cache helpers ─────────────────────────────────────────────────────────────

def _make_cache_key(texts: list[str]) -> str:
    """Return an MD5 hex string for a list of texts."""
    content = "\n".join(texts).encode("utf-8")
    return hashlib.md5(content).hexdigest()


def _load_from_cache(key: str) -> np.ndarray | None:
    cache_file = os.path.join(CACHE_DIR, f"{key}.pkl")
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    return None


def _save_to_cache(key: str, embeddings: np.ndarray) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{key}.pkl")
    with open(cache_file, "wb") as f:
        pickle.dump(embeddings, f)


# ── public API ────────────────────────────────────────────────────────────────

def embed(texts: list[str]) -> np.ndarray:
    """
    Embed a list of texts and return a (N, D) float32 numpy array.

    Results are cached to disk so identical inputs never re-run the model.

    Args:
        texts: List of strings to embed.

    Returns:
        numpy array of shape (len(texts), embedding_dim).
    """
    if not texts:
        return np.array([])

    key = _make_cache_key(texts)
    cached = _load_from_cache(key)
    if cached is not None:
        return cached

    model = _get_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    _save_to_cache(key, embeddings)
    return embeddings


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two 1-D vectors.
    Returns a float in [-1, 1].
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))
