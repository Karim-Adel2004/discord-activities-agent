# Discord Activities Dev Agent (RAG + LangGraph)

**Name:** Karim Adel Fouad El-Ghaweet  
**ID:** 221006063

An agent that helps developers build **Discord Activities** and follow the official **developer tutorials**, grounded in the [Discord API Docs](https://github.com/discord/discord-api-docs) repo.

| Tool | What it does |
|---|---|
| `search_discord_docs(query)` | RAG over `developers/activities/**/*.mdx` + `developers/tutorials/*.mdx` (+ CLIP image results, bonus 1) |
| `get_time(timezone)` | Current date and time in an IANA timezone |
| `check_discord_status()` | **Live public API** — discordstatus.com summary (bonus 3) |

## Files
| File | Purpose |
|---|---|
| `discord_activities_agent.ipynb` | Full pipeline with outputs (chunking, vector DB, sample questions, graph, traces, bonuses) |
| `rag_prep.py` | Loading, cleaning and chunking the `.mdx` files |
| `discord_rag.py` | Embeddings + Chroma (text + CLIP images), search functions |
| `discord_agent.py` | Tools, system prompt, LangGraph agent, `run_turn` helper |
| `app.py` | Streamlit chat app (bonus 2) |

## Run
```bash
git clone --depth 1 https://github.com/discord/discord-api-docs.git
pip install -U langgraph langchain-core langchain-ollama langchain-groq chromadb sentence-transformers rank_bm25 streamlit
# LLM: either a local model ...
ollama pull qwen2.5:14b
# ... or Groq
export GROQ_API_KEY=...
python -c "import discord_rag; print(discord_rag.build_index())"   # builds ./chroma_db
streamlit run app.py
```
On Colab (T4 GPU) just run the notebook top to bottom; the last cell prints a public `trycloudflare.com` link to the app.

## 1. Chunking method — header-aware (structure-based)
1. Split each page on `##` / `###` / `####` headings (never inside a code block). A docs section is one topic, so one chunk answers one question.
2. Sections > **1500 chars** are split again on paragraph boundaries with **200-char overlap**; a fenced code block is **never cut**.
3. Each chunk is prefixed with a **breadcrumb** `Page title > H2 > H3`, so short sections (e.g. "Configure your app") stay unambiguous for the embedding model.
4. Metadata: `source`, `title`, `section`, deep-link `url` (with `#anchor`), `category`.

Result: 18 files → 262 chunks (median ≈ 710 chars).
Why not fixed-size chunks: they cut sections and code in half and mix topics inside one vector.

## 2. Chunk cleaning
| What | Action | Why |
|---|---|---|
| YAML frontmatter | removed; `title` kept as metadata + breadcrumb | metadata, not content |
| MDX `import` / `export` lines | removed (outside code blocks only) | noise; code samples keep their imports |
| HTML / MDX comments | removed | invisible on the site |
| Mintlify components with a title (`Card`, `Step`, `Accordion`, `Tab`, `LinkButton`) | replaced by the **title** (+ absolute `href`) | the title is the information |
| Other JSX/HTML tags (`Info`, `Warning`, `CardGroup`, icons…) | tag removed, **inner text kept** | warnings contain real content |
| Relative links `/developers/...` | → `https://discord.com/developers/...` | clickable citations |
| Images | → `[Image: alt]`, path saved for the image index | context + bonus 1 |
| `---` rules, trailing spaces, 3+ blank lines | normalized | less noise |
| Code blocks | **kept verbatim** | code / `.env` must stay exact |

## 3. Embedding model
`BAAI/bge-base-en-v1.5` (768-d, local, free). Queries use the bge instruction prefix; vectors are L2-normalized.

**Hybrid retrieval**: top-20 dense (cosine) hits + top-20 BM25 keyword hits, merged with Reciprocal Rank Fusion (`score = Σ 1/(60 + rank)`). Dense search understands meaning; BM25 catches exact tokens like `.env`, `DISCORD_TOKEN`, `blocked:csp`. Without it, the "Configure your app" chunk that holds the `.env` block was not in the dense top-5 for the `.env` question (every chunk of that tutorial shares the same title).
Bonus 1: `clip-ViT-B-32` for the 43 raster images referenced by the Activities/Tutorials pages (2 SVGs skipped).

## 4. Vector DB
**Chroma** (persistent `./chroma_db`), **cosine** distance (`hnsw:space = cosine`). Collections: `discord_docs`, `discord_images`.

## 5–7. Sample questions, graph, traces
See the notebook sections 5, 6 and 7 (retrieved context, graph picture, and the full traces: tool called, arguments, final answer).

```mermaid
graph TD
    START([__start__]) --> agent
    agent -. tool call .-> tools
    agent -. no tool call .-> END([__end__])
    tools --> agent
```

| Sample question | Needs | Tools the agent called |
|---|---|---|
| CSP blocks my external backend API | Docs | `search_discord_docs` |
| Gateway Close Event code for Invalid Shard | Docs | `search_discord_docs` → answers "not covered" (out of index scope) |
| What's today's date? | Time | `get_time` |
| What are Linked Roles? | Both (turn 1) | `search_discord_docs` |
| `.env` variables for that tutorial + today's date | Both (turn 2) | `search_discord_docs` + `get_time` |
| Hi, what can you help me with? | None | — |
| Is Discord having an outage? (bonus 3) | Live API | `check_discord_status` |

Graph: `START → agent → (tools_condition) → tools → agent … → END`, with a `MemorySaver` checkpointer (one `thread_id` per conversation, needed for the 2-turn Linked Roles question).

Note on "Gateway Close Event code for Invalid Shard": Gateway close codes live in `developers/topics/opcodes-and-status-codes.mdx`, which is **outside** the required index (Activities + Tutorials). The agent searches, finds no matching context and says so instead of answering from memory — the expected grounded behaviour.

## LLM choice
Default: **Qwen2.5-14B-Instruct** via Ollama on the Colab T4 (free, no key). Qwen2.5-7B was tried first and rejected: it answered the CSP question from memory without calling the search tool. Set `GROQ_API_KEY` to switch to Groq `llama-3.3-70b-versatile`.

## Limitations
- CLIP ViT-B/32 is weak on dense UI screenshots with small text, so image matches are approximate (they are only attached when the distance is ≤ 0.74).
- The `trycloudflare.com` link lives only while the Colab runtime is running.
