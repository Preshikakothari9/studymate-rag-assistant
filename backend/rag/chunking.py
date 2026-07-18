"""
Sentence-aware text chunking.

Naive RAG tutorials split text every N characters, which frequently cuts a
sentence in half and hands the embedding model a fragment that means
nothing on its own. This splitter instead:

  1. Splits text into sentences (simple regex — good enough for English
     prose without pulling in a full NLP dependency like spaCy/NLTK).
  2. Packs sentences into chunks up to `max_chars`, so each chunk holds
     complete thoughts.
  3. Carries the last `overlap_sentences` sentences of a chunk into the
     start of the next one, so context isn't lost at chunk boundaries
     (a query whose answer straddles two chunks can still be retrieved).
"""

import re
from dataclasses import dataclass

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class Chunk:
    text: str
    chunk_index: int
    char_start: int
    char_end: int


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = _SENTENCE_SPLIT_RE.split(text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text: str, max_chars: int = 900, overlap_sentences: int = 2) -> list[Chunk]:
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0
    cursor = 0
    chunk_start_cursor = 0

    def flush():
        nonlocal current, current_len, chunk_start_cursor
        if not current:
            return
        chunk_str = " ".join(current)
        chunks.append(Chunk(
            text=chunk_str,
            chunk_index=len(chunks),
            char_start=chunk_start_cursor,
            char_end=chunk_start_cursor + len(chunk_str),
        ))

    for sentence in sentences:
        sentence_len = len(sentence) + 1
        if current and current_len + sentence_len > max_chars:
            flush()
            # carry overlap forward so the next chunk keeps some context
            carry = current[-overlap_sentences:] if overlap_sentences else []
            current = carry[:]
            current_len = sum(len(s) + 1 for s in current)
            chunk_start_cursor = cursor - sum(len(s) + 1 for s in carry)
        current.append(sentence)
        current_len += sentence_len
        cursor += sentence_len

    flush()
    return chunks
