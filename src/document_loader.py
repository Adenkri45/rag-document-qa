import re

import fitz  # PyMuPDF
from pathlib import Path

SENTENCE_RE = re.compile(r".*?(?:[.!?]+(?=\s|$)|$)")


def load_pdf(file_path: str) -> str:
    """Extract all text from a PDF file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"File must be a PDF: {file_path}")

    doc = fitz.open(file_path)
    full_text = ""

    for page_num, page in enumerate(doc):
        text = page.get_text()
        full_text += f"\n[Page {page_num + 1}]\n{text}"

    doc.close()
    return full_text.strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.findall(text.replace("\n", " ")) if s.strip()]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """
    Split text into sentence-aware overlapping chunks.

    Pack whole sentences up to the word budget; overlap carries trailing
    whole sentences (<= overlap words) into the next chunk. A sentence is
    never split across chunks, so an answer sentence stays intact for
    retrieval -- fixed-word chunking could split it across a boundary,
    which no ranking change can recover (eval q11).

    Returns list of dicts with chunk text and metadata.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be larger than overlap")
    sentences = split_sentences(text)
    chunks = []
    current: list[str] = []
    count = 0
    word_pos = 0
    chunk_start = 0

    def emit():
        chunk = " ".join(current)
        chunks.append({
            "chunk_id": len(chunks),
            "text": chunk,
            "word_count": len(chunk.split()),
            "start_word": chunk_start,
            "end_word": chunk_start + len(chunk.split()),
        })

    for sent in sentences:
        n = len(sent.split())
        if current and count + n > chunk_size:
            emit()
            carry, carry_words = [], 0
            for prev in reversed(current):
                w = len(prev.split())
                if carry_words + w > overlap:
                    break
                carry.insert(0, prev)
                carry_words += w
            chunk_start = word_pos - carry_words
            current, count = carry, carry_words
        if not current:
            chunk_start = word_pos
        current.append(sent)
        count += n
        word_pos += n
    if current:
        emit()
    return chunks


def load_and_chunk_pdf(file_path: str, chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """Full pipeline: PDF \u2192 text \u2192 chunks."""
    print(f"Loading PDF: {file_path}")
    text = load_pdf(file_path)
    print(f"Extracted {len(text.split())} words")

    chunks = chunk_text(text, chunk_size, overlap)
    print(f"Created {len(chunks)} chunks")

    return chunks


if __name__ == "__main__":
    # Quick test - drop any PDF in data/uploads/ and test it
    import sys
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        chunks = load_and_chunk_pdf(pdf_path)
        print(f"\nFirst chunk preview:")
        print(chunks[0]["text"][:300])
    else:
        print("Usage: python -m src.document_loader <path_to_pdf>")
