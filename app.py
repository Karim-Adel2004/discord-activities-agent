"""Streamlit chat UI for the Discord Activities agent (bonus 2).
Run:  streamlit run app.py"""
import os
import uuid

import streamlit as st

import discord_agent

st.set_page_config(page_title="Discord Activities Agent", page_icon="🎮")
st.title("🎮 Discord Activities Dev Agent")
st.caption("RAG over the official Discord Activities guides + Tutorials. "
           "Tools: search_discord_docs, get_time, check_discord_status")


@st.cache_resource
def get_agent():
    return discord_agent.build_agent()


app = get_agent()
if "thread" not in st.session_state:
    st.session_state.thread = str(uuid.uuid4())
    st.session_state.history = []

with st.sidebar:
    if st.button("New chat"):
        st.session_state.thread = str(uuid.uuid4())
        st.session_state.history = []
    st.write("Try:")
    st.write("- What are Linked Roles in Discord?")
    st.write("- My Activity is blocked by CSP when calling my backend. Why?")
    st.write("- What's today's date?")
    st.write("- Is Discord down right now?")


def show(entry):
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        for img in entry.get("images", []):
            if os.path.exists(img):
                st.image(img, width=420)
        if entry.get("calls"):
            with st.expander(f"🔧 {len(entry['calls'])} tool call(s)"):
                for c in entry["calls"]:
                    st.json(c)


for e in st.session_state.history:
    show(e)

q = st.chat_input("Ask about Discord Activities...")
if q:
    user = {"role": "user", "content": q}
    st.session_state.history.append(user)
    show(user)
    with st.spinner("Thinking..."):
        answer, calls, new = discord_agent.run_turn(app, q, st.session_state.thread)
    images = []
    for m in new:
        if m.type == "tool":
            for line in str(m.content).splitlines():
                if line.startswith("IMAGE: "):
                    images.append(line[7:].split(" | ")[0])
    bot = {"role": "assistant", "content": answer, "calls": calls, "images": images[:2]}
    st.session_state.history.append(bot)
    show(bot)
