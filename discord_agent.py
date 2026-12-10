"""LangGraph agent: search_discord_docs + get_time (+ bonus check_discord_status)."""
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

import discord_rag


@tool
def search_discord_docs(query: str) -> str:
    """Search the official Discord developer docs: the Activities guides and the Tutorials
    (linked roles, user-installable apps, hosting on Cloudflare Workers, community invites).
    Use it for ANY technical Discord question. Input: a short, focused English search query."""
    hits = discord_rag.search_text(query, k=5)
    parts = [f"[{i}] {h['section']}\nURL: {h['url']}\n{h['text']}" for i, h in enumerate(hits, 1)]
    imgs = discord_rag.search_images(query, k=2)
    if imgs:
        parts.append("Related screenshots/diagrams:\n" + "\n".join(
            f"IMAGE: {im['path']} | {im['alt'] or im['doc_title']} | {im['url']}" for im in imgs))
    return "\n\n---\n\n".join(parts)


@tool
def get_time(timezone: str = "UTC") -> str:
    """Get the current date and time in an IANA timezone such as 'UTC', 'Africa/Cairo'
    or 'America/New_York'. Use it whenever today's date or the current time is needed."""
    try:
        tz = ZoneInfo(timezone)
    except Exception:
        return f"Unknown timezone '{timezone}'. Use an IANA name like 'UTC' or 'Africa/Cairo'."
    now = datetime.now(tz)
    return json.dumps({"timezone": timezone, "date": now.strftime("%Y-%m-%d"),
                       "time": now.strftime("%H:%M:%S"), "weekday": now.strftime("%A")})


@tool
def check_discord_status() -> str:
    """Check Discord's LIVE platform status from the official public status page
    (discordstatus.com): overall status, components that are not operational and
    active incidents. Use it when the user asks whether Discord or its API is down."""
    try:
        data = requests.get("https://discordstatus.com/api/v2/summary.json", timeout=10).json()
    except Exception as e:
        return f"Could not reach discordstatus.com: {e}"
    bad = [f"{c['name']}: {c['status']}" for c in data.get("components", [])
           if c.get("status") != "operational" and not c.get("group")]
    incidents = [f"{i['name']} ({i['status']}, impact={i['impact']})" for i in data.get("incidents", [])]
    return json.dumps({"overall": data["status"]["description"],
                       "checked_at_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                       "non_operational_components": bad or "none",
                       "active_incidents": incidents or "none"})


TOOLS = [search_discord_docs, get_time, check_discord_status]

SYSTEM_PROMPT = """You are DiscordDevBuddy, an assistant that helps developers build Discord Activities and follow the official Discord developer tutorials. You always answer in English.

Tools:
- search_discord_docs: your ONLY source of Discord documentation. Its index covers ONLY the Activities guides and the Tutorials (linked roles, user-installable apps, hosting on Cloudflare Workers, community invites).
- get_time: the current date and time.
- check_discord_status: Discord's live status page.

Rules:
1. For ANY question about Discord development (Activities, SDK, proxy, CSP, OAuth2, Gateway, linked roles, tutorials, errors, codes...) you MUST call search_discord_docs BEFORE answering, even if you think you know the answer. This also applies to follow-up questions that ask for details of a tutorial (its .env variables, steps, code): search again for those details and never write them from memory.
2. Use ONLY facts that appear in the tool results, and cite the URLs you used. If the results do not contain the answer, say "This is not covered in the Discord Activities/Tutorials docs I can search." and stop there: do NOT give codes, numbers, variable names, steps or general advice from memory.
3. Whenever the user needs today's date or the time, call get_time (timezone UTC unless the user gives one). Never guess the date.
4. One question can need several tools: call every tool it needs (for example search_discord_docs AND get_time).
5. For greetings, small talk or "what can you do" questions, answer directly WITHOUT calling any tool.
6. Use the conversation history to resolve follow-ups such as "that tutorial".
7. Be concise. Put code and .env files in code blocks.
8. LANGUAGE: always write your answer in English."""


def make_llm():
    """Groq if a GROQ_API_KEY is set, otherwise a local Ollama model (no key needed)."""
    if os.environ.get("GROQ_API_KEY"):
        from langchain_groq import ChatGroq
        return ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    from langchain_ollama import ChatOllama
    return ChatOllama(model=os.environ.get("OLLAMA_MODEL", "qwen2.5:14b"), temperature=0, num_ctx=8192)


def build_agent(llm=None, checkpointer=None):
    llm_tools = (llm or make_llm()).bind_tools(TOOLS)

    def agent(state: MessagesState):
        return {"messages": [llm_tools.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)   # tool call -> "tools", else -> END
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or MemorySaver())


def run_turn(app, question, thread_id):
    """Run one user turn. Returns (final_answer, tool_calls, new_messages)."""
    cfg = {"configurable": {"thread_id": thread_id}}
    before = len(app.get_state(cfg).values.get("messages", []))
    result = app.invoke({"messages": [HumanMessage(question)]}, cfg)
    new = result["messages"][before:]
    calls = [{"tool": tc["name"], "args": tc["args"]}
             for m in new if m.type == "ai" for tc in (m.tool_calls or [])]
    return result["messages"][-1].content, calls, new
