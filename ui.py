import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/chat"

st.set_page_config(page_title="AI Support & Triage Agent", page_icon="🤖", layout="centered")
st.title("AI Customer Support & Triage Agent")
st.caption("LangGraph • FastAPI • FAISS RAG • Out-of-Scope Guardrails")

# Quick sample buttons in sidebar for easy recruiter demos
with st.sidebar:
    st.subheader("Try Sample Queries")
    st.markdown(
        "- **Policy:** What is your refund policy?\n"
        "- **Order:** Where is my order ORD-101?\n"
        "- **Critical:** My laptop battery is leaking!\n"
        "- **Out-of-Scope:** What is an LLM?"
    )
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            m = msg["meta"]
            st.caption(
                f"Category: `{m['category']}`  |  Urgency: `{m['urgency']}`  |  Latency: `{m['latency_ms']} ms`"
            )

# Chat input
if prompt := st.chat_input("Ask about orders, refunds, shipping, or report an issue..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking & triaging..."):
            try:
                res = requests.post(API_URL, json={"message": prompt}, timeout=60)
                res.raise_for_status()
                data = res.json()
                reply = data["reply"]
                meta = {
                    "category": data["category"],
                    "urgency": data["urgency"],
                    "latency_ms": data["latency_ms"],
                }
                st.markdown(reply)
                st.caption(
                    f"Category: `{meta['category']}`  |  Urgency: `{meta['urgency']}`  |  Latency: `{meta['latency_ms']} ms`"
                )
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "meta": meta}
                )
            except Exception as e:
                st.error(f"Could not reach FastAPI server at {API_URL}. Error: {e}")