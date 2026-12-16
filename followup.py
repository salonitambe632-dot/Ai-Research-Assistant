"""Follow-up Q&A over a finished report (small RAG on the report + raw findings)."""
from langchain_core.messages import HumanMessage, SystemMessage

from docstore import chunk_text, get_collection
from llm import get_llm


def _ensure_index(thread_id: str, values: dict):
    col = get_collection(f"report_{thread_id.replace('-', '')}")
    if col.count() == 0:
        chunks = [("report", c) for c in chunk_text(values.get("final_report", ""))]
        for f in values.get("findings", []):
            chunks += [("findings", c) for c in chunk_text(f"Q: {f['question']}\n{f['answer']}")]
        if chunks:
            col.add(
                ids=[f"c{i}" for i in range(len(chunks))],
                documents=[c for _, c in chunks],
                metadatas=[{"kind": k} for k, _ in chunks],
            )
    return col


def answer_followup(thread_id: str, question: str, values: dict) -> str:
    col = _ensure_index(thread_id, values)
    if col.count() == 0:
        return "There is no report to answer from yet."
    res = col.query(query_texts=[question], n_results=min(5, col.count()))
    context = "\n\n---\n\n".join(res["documents"][0])
    reply = get_llm().invoke([
        SystemMessage(content=("Answer the question using ONLY the context from a research report. Keep any "
                               "[n] citation markers. If the context does not contain the answer, say sorry.")),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
    ])
    return reply.content
