# MCP Tool Orchestrator

A FastAPI backend that orchestrates **191 mock tools** across 7 services (Gmail, Google Calendar, Google Drive, Slack, Linear, GitHub, and Perplexity) through a single `POST /chat` endpoint.

Demo walkthrough: https://www.loom.com/share/b7653cfd488342f89c15e0723eaef364

See [DESIGN.md](DESIGN.md) for architecture notes, routing tradeoffs, and orchestration details.

## How it works

Sending all 191 tool schemas to an LLM on every turn is slow, expensive, and hurts tool-selection accuracy (GitHub alone has 86 tools). This project uses a lightweight, zero-extra-dependency approach:

1. **Tool routing (`backend/helpers/router.py`)**
   - Builds an in-memory IDF-weighted keyword index over all 191 tool names, services, and descriptions using only the Python standard library.
   - Uses a `SERVICE_KEYWORDS` map and balanced per-service allocation to pick up to **10 starting tools** per turn (0 for simple greetings).
   - Reserves core read/action tools per matched service so common lookups (like `GOOGLEDRIVE_FIND_FILE` or `GMAIL_FETCH_EMAILS`) are not crowded out.
   - Keeps an internal `search_tools(query, service?)` helper available so the model can discover and load additional tools mid-turn.

2. **Orchestration loop (`backend/helpers/agent.py`)**
   - Compacts JSON schemas (strips redundant `title` fields and repeated docstrings) to cut schema tokens by roughly 4x.
   - Runs a standard OpenAI Chat Completions loop (`temperature=0`, `MAX_STEPS=10`), executing batched tool calls sequentially for deterministic in-memory state updates.
   - Cleans explicit `null` values for optional arguments with non-null defaults, decodes base64 Gmail `text/plain` bodies for the LLM (while keeping raw results in `tool_calls`), and feeds tool errors back so the model can recover cleanly.
   - Logs every real workspace tool call in the returned `tool_calls` array.

3. **Entry point (`backend/solution.py`)**
   - Thin `POST /chat` handler delegating to `run_chat`.

## Key files

- `backend/solution.py` — `POST /chat` entry point
- `backend/helpers/router.py` — keyword/IDF tool index and dynamic lookup
- `backend/helpers/agent.py` — schema compaction and orchestration loop
- `backend/main.py` — FastAPI server, tool registry, and mock service endpoints
- `backend/chat_schema.py` — Pydantic request/response schemas
- `backend/*_mock/` — mocked tools and in-memory state for all 7 services
- `backend/cli.py` — interactive CLI/REPL for testing locally
- `DESIGN.md` — design notes and tradeoffs

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/) (or any virtualenv installing `backend/pyproject.toml`).

```bash
cp .env.example .env
# Add OPENAI_API_KEY (defaults to gpt-4.1-mini).
# Optionally set OPENAI_BASE_URL and OPENAI_MODEL to use any OpenAI-compatible provider.

cd backend
uv sync --frozen
```

## Running the server

```bash
./backend/.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Endpoints:
- `GET /health` — health check
- `GET /tools` — full catalog of 191 tools with JSON schemas
- `POST /reset` — reset all in-memory mock state
- `GET /state` — inspect current mock state
- `POST /chat` — run the orchestrator

Example request:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What conversations do I have in Slack?"}]}'
```

## Interactive CLI

With the server running:

```bash
./backend/.venv/bin/python -m backend.cli repl
```

Useful REPL commands: `:help`, `:tools`, `:reset`, `:state`, `:raw`.

## Tests

```bash
./backend/.venv/bin/python -m unittest discover -s backend/tests -t . -v
```
