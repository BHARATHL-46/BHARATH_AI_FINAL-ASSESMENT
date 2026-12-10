"""Streamlit chat interface for the India Union Budget 2024-25 assistant."""

from __future__ import annotations

import re

import streamlit as st

from graph import graph


st.set_page_config(page_title="Budget Research Desk", page_icon="B", layout="wide")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "streamlit-default"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_name" not in st.session_state:
    st.session_state.user_name = None


@st.dialog("Start a new chat?")
def confirm_new_chat() -> None:
    st.write("This clears the messages and starts a fresh conversation thread.")
    if st.button("Start new chat", type="primary", use_container_width=True):
        st.session_state.thread_id = f"streamlit-{len(st.session_state.messages)}-{id(st.session_state)}"
        st.session_state.messages = []
        st.rerun()


left, right = st.columns([1, 5], gap="large")
with left:
    st.markdown("### Union Budget\n**2024-25**")
    st.caption("Full Budget / 23 July 2024")
    if st.button("+ New chat", use_container_width=True):
        confirm_new_chat()
    st.divider()
    st.caption("Indexed sources")
    st.markdown("1. Budget Speech\n2. Budget at a Glance\n3. Key to Budget Documents\n4. PIB Budget Summary\n5. PRS Budget Analysis")

with right:
    st.title("Budget Research Desk")
    st.caption("Source-limited answers for the India Union Budget 2024-25")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for source in message.get("sources", []):
                if source["id"] == "CSV1":
                    st.caption(
                        f"{source['id']} · {source['file_name']}, "
                        f"CSV row {source['row']}, columns {source['column']}"
                    )
                else:
                    st.markdown(
                        f"[{source['id']} · {source['file_name']}, p. {source['page']}]({source['url']})"
                    )

    question = st.chat_input("Ask a question about the full 2024-25 Budget")
    if question:
        st.session_state.messages.append({"role": "user", "content": question, "sources": []})
        with st.chat_message("user"):
            st.markdown(question)

        name_match = re.match(
            r"^\s*(?:my name is|i am|i'm|call me)\s+([^\W\d_][^\W\d_' -]{0,39})\s*[.!?]*\s*$",
            question,
            re.IGNORECASE,
        )
        if name_match:
            answer = f"Nice to meet you, {name_match.group(1)}. I'll use your name in future greetings."
            sources = []
            st.session_state.user_name = name_match.group(1)
        elif re.match(r"^(?:what(?:'s| is) my name|do you remember my name)\??$", question.strip(), re.IGNORECASE):
            answer = f"Your name is {st.session_state.user_name}." if st.session_state.user_name else "I don't know your name yet. Tell me 'My name is ...'."
            sources = []
        else:
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            prior_state = graph.get_state(config).values
            prior_history = prior_state.get("thread_history", []) if isinstance(prior_state, dict) else []
            result = graph.invoke(
                {
                    "question": question.strip(),
                    "user_name": st.session_state.user_name or "",
                    "thread_history": prior_history,
                },
                config=config,
            )
            answer = result.get("answer", "I don't have enough reliable information")
            sources = result.get("sources", [])

        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
        with st.chat_message("assistant"):
            st.markdown(answer)
            for source in sources:
                if source["id"] == "CSV1":
                    st.caption(
                        f"{source['id']} · {source['file_name']}, "
                        f"CSV row {source['row']}, columns {source['column']}"
                    )
                else:
                    st.markdown(
                        f"[{source['id']} · {source['file_name']}, p. {source['page']}]({source['url']})"
                    )
