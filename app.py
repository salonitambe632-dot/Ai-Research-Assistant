"""Streamlit UI.   streamlit run app.py"""
import uuid

import markdown as md
import streamlit as st
from langgraph.types import Command

from followup import answer_followup
from graph import build_graph

st.set_page_config(page_title="AI Research Assistant", page_icon="🔎", layout="wide")

NODE_LABELS = {
    "planner": "🧭 Planner drafted the research plan",
    "plan_review": "⏸️ Plan review",
    "researcher": "🔎 A researcher finished a sub-question",
    "summarizer": "✍️ Summarizer wrote a draft",
    "verifier": "🔍 Verifier fact-checked the draft",
    "critic": "🧐 Critic reviewed coverage",
    "final_review": "⏸️ Final review",
    "finalize": "✅ Report finalized",
}


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()
ss = st.session_state
for key, default in [("thread_id", None), ("payload", None), ("report", None), ("pending", None), ("chat", [])]:
    ss.setdefault(key, default)


# ───────────── callbacks (cheap: they only record what to do next) ─────────────
def start():
    topic = ss.topic_input.strip()
    if not topic:
        return
    ss.thread_id, ss.payload, ss.report, ss.chat = str(uuid.uuid4()), None, None, []
    ss.pending = {"topic": topic, "language": ss.lang_input}


def submit_plan():
    new = [l.strip() for l in ss[f"plan_{ss.thread_id}"].splitlines() if l.strip()]
    if new and new != ss.payload["plan"]:
        ss.pending = Command(resume={"action": "edit", "plan": new})
    else:
        ss.pending = Command(resume={"action": "approve"})


def approve():
    ss.pending = Command(resume={"action": "approve"})


def revise():
    ss.pending = Command(resume={"action": "revise", "feedback": ss[f"fb_{ss.thread_id}"].strip()})


def run(graph_input):
    config = {"configurable": {"thread_id": ss.thread_id}}
    payload = None
    with st.status("Agents are working…", expanded=True) as status:
        try:
            for chunk in graph.stream(graph_input, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        payload = update[0].value
                    else:
                        st.write(NODE_LABELS.get(node, node))
            status.update(label="Waiting for your decision" if payload else "Done", state="complete")
        except Exception as exc:
            status.update(label="Something went wrong", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
    ss.payload = payload
    if payload is None:
        ss.report = graph.get_state(config).values.get("final_report")


# ───────────── page ─────────────
st.title("🔎 AI Research Assistant")
st.caption("Planner → human review → parallel researchers → summarizer ⇄ verifier → critic → human review → report")

with st.sidebar:
    st.header("New research")
    st.text_input("Topic", key="topic_input", placeholder="e.g. How do enterprises use RAG?")
    st.selectbox("Report language", ["English", "Marathi", "Hindi"], key="lang_input")
    st.button("Start research", type="primary", on_click=start)
    st.markdown("---")
    st.caption("Tip: run `python ingest.py` to let the researcher search your own PDFs/notes.")
    if ss.thread_id:
        st.caption(f"Thread: `{ss.thread_id}`")

if ss.pending is not None:
    graph_input, ss.pending = ss.pending, None
    run(graph_input)

payload = ss.payload
if payload and payload["type"] == "plan_review":
    st.subheader("📋 Review the research plan")
    st.write("Edit, add or delete sub-questions (one per line), then continue.")
    st.text_area("Sub-questions", value="\n".join(payload["plan"]), height=180, key=f"plan_{ss.thread_id}")
    st.button("Run research", type="primary", on_click=submit_plan)

elif payload and payload["type"] == "final_review":
    st.subheader("📝 Review the draft")
    v, crit = payload["verification"], payload.get("critique", {})
    cols = st.columns(3)
    cols[0].metric("Verifier", "Passed" if v["passed"] else "Issues left")
    cols[1].metric("Issues per pass", " → ".join(map(str, payload["verification_history"])) or "—")
    cols[2].metric("Critic gaps found", len(crit.get("gaps", [])))
    for issue in v["issues"]:
        st.warning(issue)
    for gap in crit.get("gaps", []):
        st.info(f"Critic: {gap}")
    st.markdown(payload["draft"])
    st.text_area("Feedback (only needed if you want changes)", key=f"fb_{ss.thread_id}")
    c1, c2 = st.columns(2)
    c1.button("✅ Approve", type="primary", on_click=approve)
    c2.button("🔁 Request changes", on_click=revise)

elif ss.report:
    st.subheader("✅ Final report")
    st.markdown(ss.report)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Markdown", ss.report, file_name="report.md", mime="text/markdown")
    d2.download_button("⬇️ HTML (print to PDF)", md.markdown(ss.report, extensions=["extra"]),
                       file_name="report.html", mime="text/html")

    st.divider()
    st.subheader("💬 Ask follow-up questions")
    for role, msg in ss.chat:
        st.chat_message(role).markdown(msg)
    question = st.chat_input("Ask something about this report…")
    if question:
        ss.chat.append(("user", question))
        st.chat_message("user").markdown(question)
        values = graph.get_state({"configurable": {"thread_id": ss.thread_id}}).values
        with st.chat_message("assistant"):
            with st.spinner("Searching the report…"):
                answer = answer_followup(ss.thread_id, question, values)
            st.markdown(answer)
        ss.chat.append(("assistant", answer))
else:
    st.info("Enter a topic in the sidebar and click **Start research**.")
