"""
pdf_reader.py
-------------
Extracts text and images from a PDF file.

Text   → used immediately by the chunker/embedder pipeline.
Images → extracted as raw bytes; ready for the future CLIP image-embedding
         module (not used in the MVP).
"""

import fitz  # PyMuPDF
from pathlib import Path


def extract_text(pdf_path: str) -> str:
    """
    Extract all text from a PDF file.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A single string containing the full text of the document.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError:        If the file is not a valid PDF or contains no text.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

    doc = fitz.open(str(path))
    pages_text = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if text.strip():
            pages_text.append(text)

    doc.close()

    full_text = "\n\n".join(pages_text)
    if not full_text.strip():
        raise ValueError("No extractable text found in the PDF.")

    return full_text


def extract_images(pdf_path: str) -> list[dict]:
    """
    Extract images from a PDF file.

    Returns a list of dicts, each containing:
        - page    : page number (1-indexed)
        - index   : image index on that page
        - ext     : image extension (e.g. 'png', 'jpeg')
        - data    : raw image bytes

    NOTE: This function is a hook for the future CLIP integration.
          It is not called anywhere in the MVP.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(str(path))
    images = []

    for page_num, page in enumerate(doc, start=1):
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)
            images.append(
                {
                    "page": page_num,
                    "index": img_index,
                    "ext": base_image["ext"],
                    "data": base_image["image"],
                }
            )

    doc.close()
    return images
