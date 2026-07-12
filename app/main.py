"""FastAPI application exposing the agentic RAG assistant."""

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import config
from app.agent import AgenticRAG
from app.ingestion import SUPPORTED_EXTENSIONS, build_chunks
from app.vectorstore import VectorStore

app = FastAPI(
    title="Agentic RAG Assistant",
    description="Document Q&A with an agentic retrieval loop and cited answers.",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

_store: VectorStore | None = None
_agent: AgenticRAG | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


def get_agent() -> AgenticRAG:
    global _agent
    if _agent is None:
        _agent = AgenticRAG(store=get_store())
    return _agent


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class AskResponse(BaseModel):
    answer: str
    steps: list[dict]
    sources: list[dict]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": get_store().count()}


@app.get("/documents")
def documents():
    return {"documents": get_store().list_sources()}


@app.post("/ingest")
async def ingest(file: UploadFile):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    upload_dir = Path(config.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())

    try:
        chunks = build_chunks(dest)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to parse file: {exc}")

    added = get_store().add_chunks(chunks)
    return {"file": dest.name, "chunks_added": added}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if get_store().count() == 0:
        raise HTTPException(
            status_code=409,
            detail="Knowledge base is empty. Ingest at least one document first.",
        )
    try:
        result = get_agent().run(request.question)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")

    return AskResponse(
        answer=result.answer,
        steps=[asdict(step) for step in result.steps],
        sources=result.sources,
    )
