"""
chunker.py
----------
Semantic chunking: groups sentences into chunks based on embedding similarity.

How it works:
  1. Split the full text into sentences.
  2. Embed every sentence with the shared embedder.
  3. Walk through consecutive sentence pairs and compute cosine similarity.
  4. When similarity drops below `threshold` (topic shift detected), start a
     new chunk.
  5. Enforce a `max_sentences` cap per chunk to avoid very large chunks.

Why semantic over fixed-size?
  Fixed-size chunking may cut in the middle of an idea. Semantic chunking
  keeps related sentences together, which improves retrieval precision.
"""

import re

import numpy as np

from embedder import embed, cosine_similarity


# ── helpers ───────────────────────────────────────────────────────────────────

def _split_sentences(text: str) -> list[str]:
    """
    Split text into individual sentences.
    Handles common abbreviations by requiring at least one word character
    after the punctuation + space.
    """
    # Split on '. ', '! ', '? ' followed by uppercase or digit
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    # Strip and filter empty strings
    return [s.strip() for s in sentences if s.strip()]


# ── public API ────────────────────────────────────────────────────────────────

def semantic_chunk(
    text: str,
    threshold: float = 0.45,
    max_sentences: int = 10,
) -> list[str]:
    """
    Split `text` into semantically coherent chunks.

    Args:
        text:          Full document text.
        threshold:     Cosine similarity below which a new chunk is started.
                       Lower  → more chunks (finer granularity).
                       Higher → fewer chunks (coarser granularity).
        max_sentences: Hard cap on sentences per chunk.

    Returns:
        List of chunk strings.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return []

    # Single sentence → return as one chunk
    if len(sentences) == 1:
        return sentences

    # Embed all sentences at once (cache-aware)
    embeddings = embed(sentences)  # shape: (N, D)

    chunks: list[str] = []
    current: list[str] = [sentences[0]]

    for i in range(1, len(sentences)):
        sim = cosine_similarity(embeddings[i - 1], embeddings[i])
        topic_shift = sim < threshold
        size_limit = len(current) >= max_sentences

        if topic_shift or size_limit:
            # Flush current chunk
            chunks.append(" ".join(current))
            current = [sentences[i]]
        else:
            current.append(sentences[i])

    # Flush remaining sentences
    if current:
        chunks.append(" ".join(current))

    return chunks
