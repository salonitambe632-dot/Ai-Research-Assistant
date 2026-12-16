# AI Research Assistant (LangGraph multi-agent)

Planner → **[human approves plan]** → N parallel Researchers (web + your own docs) → Summarizer ⇄ Verifier → Critic (may trigger extra research) → **[human approves report]** → translated report + sources → follow-up chat.

```mermaid
flowchart TD
    S([START]) --> P[Planner]
    P --> HR1{{Human review: plan}}
    HR1 -->|Send per sub-question| R[Researchers x N<br/>web_search / fetch_page / search_my_docs]
    R --> SUM[Summarizer]
    SUM --> V[Verifier<br/>truth check]
    V -->|issues & retries left| SUM
    V -->|passed / retries used| C[Critic<br/>coverage check]
    C -->|gaps: new questions| R
    C -->|good coverage| HR2{{Human review: report}}
    HR2 -->|revise + feedback| SUM
    HR2 -->|approve| F[Finalize<br/>translate + sources]
    F --> E([END])
```

## What's in the box
| Feature | File |
|---|---|
| Shared typed state + reducers | `state.py` |
| Agents / nodes (planner, researcher, summarizer, verifier, critic, finalize) | `agents.py` |
| Graph wiring, parallel `Send`, conditional edges, **SQLite checkpointer** | `graph.py` |
| Tools: web search, page fetch (cached), **private-docs RAG (ChromaDB)**, **source credibility rating** | `tools.py`, `docstore.py`, `ingest.py` |
| **Streamlit UI** with live agent progress, plan editing, approve/revise, downloads | `app.py` |
| CLI with human prompts | `main.py` |
| REST API (start / resume) | `api.py` |
| **Evaluation** (faithfulness, citation validity, verifier effect, latency, tokens) | `eval.py` |
| **Follow-up chat** over the finished report (RAG) | `followup.py` |
| **Marathi / Hindi report** (translator step in `finalize`) | `agents.finalize` |
| Retries, timeouts, per-researcher failure isolation, caching | `llm.py`, `agents.researcher`, `tools.py` |
| Docker | `Dockerfile` |

## Run
```bash
pip install -r requirements.txt
cp .env.example .env            # add GROQ_API_KEY
python ingest.py                # optional: index ./docs (PDF / md / txt)
streamlit run app.py            # UI
python main.py "your topic" --lang Marathi   # CLI
uvicorn api:app --reload        # API
python eval.py                  # quality numbers for your README
```

Docker:
```bash
docker build -t research-assistant .
docker run -p 8501:8501 --env-file .env -v $(pwd)/data:/app/data research-assistant
```

## Notes
- Paused runs live in `data/checkpoints.sqlite`; the same `thread_id` can be resumed after a restart.
- LangSmith: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` — no code change needed.
- Chroma downloads its default embedding model on first use (needs internet once).
- Interrupts re-run the node from the top on resume, so keep side effects out of nodes before `interrupt()`.
- Credibility rating is a simple domain heuristic (`tools.rate_source`); extend the lists for your domain.
