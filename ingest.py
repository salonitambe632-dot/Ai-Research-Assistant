"""Index your own documents so the Researcher can search them.

    python ingest.py            # indexes everything in ./docs (.pdf .md .txt)
"""
import os
import sys

from pypdf import PdfReader

from docstore import chunk_text, get_collection

SUPPORTED = (".pdf", ".md", ".txt")


def read_file(path: str) -> str:
    if path.lower().endswith(".pdf"):
        return "\n".join((page.extract_text() or "") for page in PdfReader(path).pages)
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def main(folder: str = "docs"):
    col = get_collection("my_docs")
    total = 0
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(SUPPORTED):
            continue
        chunks = chunk_text(read_file(os.path.join(folder, name)))
        if not chunks:
            continue
        col.upsert(
            ids=[f"{name}-{i}" for i in range(len(chunks))],
            documents=chunks,
            metadatas=[{"source": name}] * len(chunks),
        )
        total += len(chunks)
        print(f"  ✔ {name}: {len(chunks)} chunks")
    print(f"Done. Collection 'my_docs' now holds {col.count()} chunks ({total} added/updated).")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs")
