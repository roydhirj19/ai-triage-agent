import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from langchain_core.messages import HumanMessage
from app.agent import support_agent

st.set_page_config(page_title="AI Triage Agent", page_icon="🤖", layout="centered")
st.title("AI Customer Support & Incident Triage Agent")
st.caption("Ask about policies (refunds, shipping, warranty), order status (e.g., ORD-101), or report a product issue.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

user_query = st.chat_input("Type your support query here...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Triaging your request..."):
            try:
                out = support_agent.invoke({"messages": [HumanMessage(content=user_query)]})
                reply = out["messages"][-1].content
                category = out.get("category", "unknown")
                urgency = out.get("urgency", "unknown")
                meta = f"Category: `{category}` | Urgency: `{urgency}`"

                st.markdown(reply)
                st.caption(meta)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "meta": meta}
                )
            except Exception as e:
                st.error(f"Error: {e}")