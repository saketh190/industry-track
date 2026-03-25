"""
vector_store.py
---------------
Thin wrapper around a FAISS IndexFlatL2.

Responsibilities:
  - Build an index from a list of (chunk, embedding) pairs.
  - Search for the top-K most similar chunks given a query embedding.
  - Persist the index + chunk list to disk and reload them.

Why FlatL2?
  For document-level RAG (hundreds to low-thousands of chunks), an exact
  brute-force search (FlatL2/FlatIP) is fast enough and produces perfect
  recall. Approximate methods (IVF, HNSW) are only needed at millions of
  vectors.
"""

import os
import pickle

import faiss
import numpy as np

# Default location to persist the FAISS index and chunk metadata
DEFAULT_INDEX_DIR = ".cache/faiss"


class VectorStore:
    """
    A simple FAISS-backed vector store.

    Attributes:
        chunks  : list of original text chunks (parallel to index vectors).
        index   : FAISS index object.
    """

    def __init__(self) -> None:
        self.chunks: list[str] = []
        self.index: faiss.IndexFlatL2 | None = None

    # ── building ──────────────────────────────────────────────────────────────

    def build(self, chunks: list[str], embeddings: np.ndarray) -> None:
        """
        Build the FAISS index from pre-computed embeddings.

        Args:
            chunks:     Text chunks (same order as embeddings rows).
            embeddings: float32 numpy array of shape (N, D).
        """
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks vs {embeddings.shape[0]} embeddings."
            )

        embeddings = embeddings.astype(np.float32)
        dim = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        self.chunks = list(chunks)

    # ── searching ─────────────────────────────────────────────────────────────

    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[str]:
        """
        Find the top-K most relevant chunks for a query embedding.

        Args:
            query_embedding: 1-D float32 array of shape (D,).
            k:               Number of results to return.

        Returns:
            List of chunk strings ordered by relevance (closest first).
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build() or load() first.")

        k = min(k, len(self.chunks))
        query = query_embedding.astype(np.float32).reshape(1, -1)
        _, indices = self.index.search(query, k)

        return [self.chunks[i] for i in indices[0] if i != -1]

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, directory: str = DEFAULT_INDEX_DIR) -> None:
        """Persist the FAISS index and chunk list to disk."""
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self, directory: str = DEFAULT_INDEX_DIR) -> bool:
        """
        Load a previously saved index from disk.

        Returns:
            True if loaded successfully, False if no saved index found.
        """
        index_path = os.path.join(directory, "index.faiss")
        chunks_path = os.path.join(directory, "chunks.pkl")

        if not (os.path.exists(index_path) and os.path.exists(chunks_path)):
            return False

        self.index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)
        return True

    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0
