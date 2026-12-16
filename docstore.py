"""Thin ChromaDB helpers shared by tools, ingestion and the follow-up chat."""
import os
from typing import List

import chromadb

DATA_DIR = os.getenv("DATA_DIR", "data")
_client = None


def get_client():
    global _client
    if _client is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        _client = chromadb.PersistentClient(path=os.path.join(DATA_DIR, "chroma"))
    return _client


def get_collection(name: str):
    # Uses Chroma's default embedding model (downloaded automatically on first use).
    return get_client().get_or_create_collection(name)


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> List[str]:
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks
