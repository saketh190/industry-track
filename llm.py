"""
llm.py
------
All Gemini API calls live here. Uses the new `google-genai` SDK.

Each function receives a small list of retrieved chunks (not the full PDF),
which dramatically reduces token usage while preserving answer quality.

Setup:
    Set the GOOGLE_API_KEY environment variable before running.
    Get a free key at https://aistudio.google.com/app/apikey
"""

import os
import ast

from dotenv import load_dotenv
from google import genai

# Load .env file if present (GOOGLE_API_KEY)
load_dotenv()

# ── configuration ─────────────────────────────────────────────────────────────
MODEL_NAME = "gemini-2.5-flash"  # free tier, fast, good quality


def _get_client() -> genai.Client:
    """Create and return a Gemini client using the env API key."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY environment variable not set. "
            "Get your free key at https://aistudio.google.com/app/apikey"
        )
    return genai.Client(api_key=api_key)


def _context_block(chunks: list[str]) -> str:
    """Format retrieved chunks into a readable context block."""
    return "\n\n---\n\n".join(chunks)


def _generate(prompt: str) -> str:
    """Send a prompt to Gemini and return the response text."""
    client = _get_client()
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    return response.text.strip()


# ── public API ────────────────────────────────────────────────────────────────

def generate_summary(chunks: list[str]) -> str:
    """
    Generate a concise summary from retrieved chunks.

    Args:
        chunks: Top-K most relevant text chunks from the paper.

    Returns:
        A clear, concise summary paragraph (200-300 words).
    """
    context = _context_block(chunks)
    prompt = f"""You are an expert research paper analyst.

Below are the most important excerpts from a research paper:

{context}

Write a clear, concise summary (200-300 words) that covers:
- What problem the paper addresses
- The proposed approach or methodology
- Key results or findings
- Why this matters

Use plain language. Avoid unnecessary jargon."""
    return _generate(prompt)


def extract_concepts(chunks: list[str]) -> list[str]:
    """
    Extract the top 5-7 key technical concepts from the paper.

    Returns:
        A list of concept name strings.
    """
    context = _context_block(chunks)
    prompt = f"""You are an expert research paper analyst.

Below are key excerpts from a research paper:

{context}

List the 5 to 7 most important technical concepts, methods, or terms
introduced or central to this paper.

Return ONLY a plain Python list like:
["Concept 1", "Concept 2", "Concept 3"]

No explanation, no markdown, just the list."""

    raw = _generate(prompt)

    # Parse the list safely
    try:
        concepts = ast.literal_eval(raw)
        if isinstance(concepts, list):
            return [str(c).strip() for c in concepts]
    except Exception:
        pass

    # Fallback: split by newlines
    concepts = [
        line.strip().strip('"-,[]').strip()
        for line in raw.splitlines()
        if line.strip()
    ]
    return [c for c in concepts if c][:7]


def explain_concept(concept: str, chunks: list[str]) -> str:
    """
    Explain a single technical concept in simple terms using paper context.

    Returns:
        A 2-3 sentence plain-English explanation.
    """
    context = _context_block(chunks)
    prompt = f"""You are a teacher explaining complex research to an undergraduate student.

Context from the paper:
{context}

Explain "{concept}" in 2-3 simple sentences.
- Use an analogy if helpful.
- Avoid technical jargon.
- Be concrete and easy to understand."""
    return _generate(prompt)


def answer_question(question: str, chunks: list[str]) -> str:
    """
    Answer a user question using retrieved context from the paper.

    Returns:
        A grounded answer based strictly on the retrieved context.
    """
    context = _context_block(chunks)
    prompt = f"""You are a research assistant. Answer the question below using
ONLY the provided context from the paper. If the answer is not in the context,
say "I couldn't find that in the paper."

Context:
{context}

Question: {question}

Answer:"""
    return _generate(prompt)
