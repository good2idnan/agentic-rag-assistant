# 📚 Agentic RAG Assistant

**Document Q&A that thinks before it answers.** Instead of a fixed *retrieve → answer* pipeline, an LLM agent decides when to search, reformulates weak queries, runs multiple searches for multi-part questions, and returns grounded answers with citations — with the full tool-call trace visible in the UI.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-pytest-brightgreen)

## Why this project

Most RAG demos are a single retrieve-then-generate call. Real questions don't work like that: they have multiple parts, the first search query is often wrong, and users need to know *where* an answer came from. This project implements an **agentic retrieval loop** on top of classic RAG:

- The agent **decides** whether and how often to call tools (OpenAI function calling).
- Weak results? It **rewrites the query** and searches again.
- Multi-part question? It runs **one search per sub-question**.
- Every claim is **cited** as `[source, p. page]`, and the UI shows every tool call the agent made.
- If the documents don't contain the answer, it **says so** instead of hallucinating.

The agent loop is implemented **from scratch** (no LangChain) — ~150 lines you can actually read — to demonstrate how tool-calling agents work under the hood.

## Architecture

```mermaid
flowchart LR
    UI[Web UI / CLI] --> API[FastAPI]
    API --> AGENT[Agent loop]
    AGENT -->|tool: search_documents| VS[(ChromaDB\nlocal embeddings)]
    AGENT -->|tool: list_sources| VS
    AGENT -->|chat completions| LLM[Any OpenAI-compatible LLM\nOllama / OpenAI / Groq]
    INGEST[PDF / MD / TXT] -->|chunk + embed| VS
```

**Stack:** Python 3.11+ · FastAPI · ChromaDB (local ONNX embeddings — no embedding API needed) · OpenAI SDK pointed at any compatible endpoint · vanilla-JS chat UI · pytest.

## Quickstart

```bash
git clone https://github.com/<you>/agentic-rag-assistant.git
cd agentic-rag-assistant
python -m venv .venv
.venv\Scripts\activate        # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env
```

**Free & local (default):** install [Ollama](https://ollama.com), then `ollama pull llama3.1` — no API key needed.
**Hosted:** edit `.env` and point `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` at OpenAI, Groq, or any OpenAI-compatible provider.

```bash
# index some documents
python cli.py ingest docs/handbook.pdf notes.md

# ask from the terminal
python cli.py ask "What is the refund policy?"

# or run the web app
uvicorn app.main:app --reload
# → open http://127.0.0.1:8000
```

## API

| Method | Route        | Description                                   |
|--------|--------------|-----------------------------------------------|
| GET    | `/health`    | Status + number of indexed chunks             |
| POST   | `/ingest`    | Upload a PDF/MD/TXT file (multipart)          |
| GET    | `/documents` | List ingested documents                       |
| POST   | `/ask`       | `{"question": "..."}` → answer, steps, sources |

Example response from `/ask`:

```json
{
  "answer": "Employees receive 20 vacation days [handbook.pdf, p. 3].",
  "steps": [
    {"tool": "search_documents", "arguments": {"query": "vacation days policy"}, "result_preview": "..."}
  ],
  "sources": [{"source": "handbook.pdf", "page": 3}]
}
```

## How the agent loop works

1. The user question is sent to the LLM together with two tool schemas: `search_documents` and `list_sources`.
2. If the model returns tool calls, they are executed against ChromaDB and the results are appended to the conversation; the loop repeats (up to `MAX_AGENT_STEPS`).
3. When the model answers without requesting tools, that text — with citations — is returned along with the recorded trace.
4. If the step budget is exhausted, the agent is forced to produce a final answer from what it has gathered.

The trace (`steps`) makes agent behavior observable — you can see it reformulate queries and split multi-part questions in real time.

## Engineering notes

- **Idempotent ingestion** — chunk IDs are content hashes, so re-ingesting a file never duplicates data.
- **Paragraph-aware chunking** with sliding-window overlap, so answers aren't cut off at chunk boundaries.
- **Provider-agnostic** — one env var switches between local (Ollama) and hosted (OpenAI/Groq) inference; useful where data privacy matters (e.g., healthcare).
- **Tested without a network** — the agent loop is covered by pytest using a scripted fake LLM, so CI needs no API key.

```bash
pytest -v
```

## Project structure

```
app/
├── agent.py        # agentic tool-calling loop (the core)
├── ingestion.py    # PDF/MD/TXT loading + chunking
├── vectorstore.py  # ChromaDB wrapper, local embeddings
├── llm.py          # OpenAI-compatible client
├── main.py         # FastAPI endpoints
└── config.py       # env-based settings
cli.py              # ingest / ask / chat / sources commands
static/index.html   # chat UI with agent-trace display
tests/              # pytest suite (fake-LLM agent tests + chunking tests)
```

## Roadmap

- [ ] Streaming responses (SSE)
- [ ] Reranking retrieved chunks (cross-encoder)
- [ ] Answer groundedness self-check step
- [ ] Evaluation harness (RAGAS)
- [ ] Docker + one-click deploy

## License

[MIT](LICENSE)
