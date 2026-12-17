# Sample private notes (replace with your own PDFs / notes)

Retrieval-Augmented Generation (RAG) combines a retriever with a language model.
The retriever finds relevant chunks from a document store and the model answers
using only those chunks, which reduces hallucination.

Our internal pilot used ChromaDB with 800-character chunks and 120-character overlap.
Top-4 retrieval gave the best balance between recall and prompt length.
