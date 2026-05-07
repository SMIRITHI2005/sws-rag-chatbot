from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import CHAT_HISTORY_PATH, COLLECTION_NAME, DOCS_PATH
from app.conversation_store import ConversationStore
from app.rag import rag_service
from app.schemas import ChatMessage, ChatRequest, ChatResponse, ChatSessionDetail, ChatSessionSummary, IngestResponse

app = FastAPI(title="SWS AI RAG Chatbot", version="1.0.0")
conversation_store = ConversationStore(CHAT_HISTORY_PATH)


def _session_summary(session) -> ChatSessionSummary:
    return ChatSessionSummary(
        session_id=session.session_id,
        title=session.title,
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=session.message_count,
    )


def _message_model(message) -> ChatMessage:
    return ChatMessage(
        role=message.role,
        content=message.content,
        created_at=message.created_at,
    )


def _message_payload(message) -> dict:
    return {
        "role": message.role,
        "content": message.content,
        "created_at": message.created_at,
    }

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(frontend_dir / "index.html")


@app.post("/api/ingest", response_model=IngestResponse)
def ingest_documents() -> IngestResponse:
    try:
        indexed_documents, indexed_chunks = rag_service.ingest_directory(DOCS_PATH)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(
        indexed_documents=indexed_documents,
        indexed_chunks=indexed_chunks,
        collection_name=COLLECTION_NAME,
    )


@app.post("/api/sessions", response_model=ChatSessionSummary)
def create_session() -> ChatSessionSummary:
    session = conversation_store.create_session()
    return _session_summary(session)


@app.get("/api/sessions", response_model=list[ChatSessionSummary])
def list_sessions() -> list[ChatSessionSummary]:
    return [_session_summary(session) for session in conversation_store.list_sessions(limit=50)]


@app.get("/api/sessions/{session_id}", response_model=ChatSessionDetail)
def get_session(session_id: str) -> ChatSessionDetail:
    session = conversation_store.ensure_session(session_id)
    messages = conversation_store.get_messages(session_id)
    return ChatSessionDetail(
        session=_session_summary(session),
        messages=[_message_model(message) for message in messages],
    )


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    conversation_store.delete_session(session_id)
    return {"status": "deleted", "session_id": session_id}


@app.post("/api/ingest/upload", response_model=IngestResponse)
async def upload_and_ingest(files: list[UploadFile] = File(...)) -> IngestResponse:
    saved = 0
    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            continue

        target = DOCS_PATH / file.filename
        data = await file.read()
        target.write_bytes(data)
        saved += 1

    if saved == 0:
        raise HTTPException(status_code=400, detail="No valid PDF files uploaded.")

    try:
        indexed_documents, indexed_chunks = rag_service.ingest_directory(DOCS_PATH)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(
        indexed_documents=indexed_documents,
        indexed_chunks=indexed_chunks,
        collection_name=COLLECTION_NAME,
    )


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        session_id = request.session_id or conversation_store.create_session().session_id
        session = conversation_store.ensure_session(session_id)
        history = [_message_payload(message) for message in conversation_store.get_messages(session.session_id)]
        conversation_store.add_message(session.session_id, "user", request.question)
        result = rag_service.answer(request.question, history=history)
        conversation_store.add_message(session.session_id, "assistant", result["answer"])

        if session.title == "New chat":
            title = request.question.strip().rstrip("?.!")[:60] or "New chat"
            conversation_store.update_title(session.session_id, title)
            session = conversation_store.ensure_session(session.session_id)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    messages = conversation_store.get_messages(session.session_id)
    return ChatResponse(
        **result,
        session_id=session.session_id,
        messages=[_message_model(message) for message in messages],
    )


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}
