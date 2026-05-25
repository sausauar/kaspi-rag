from fastapi import FastAPI, HTTPException

from .config import get_settings
from .history import ChatHistoryStore
from .rag import RagService
from .schemas import ChatRequest, ChatResponse, HealthResponse
from .vectorstore import VectorStoreService

settings = get_settings()
history_store = ChatHistoryStore(limit=settings.history_limit)
vectorstore_service = VectorStoreService(settings)
rag_service = RagService(settings, vectorstore_service, history_store)

app = FastAPI(
    title="Kaspi RAG Assistant API",
    description="RAG assistant over Kaspi Guide with FastAPI, ChromaDB and chat history.",
    version="1.0.0",
)


@app.on_event("startup")
def startup() -> None:
    vectorstore_service.ensure_ready()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", vectorstore=f"{vectorstore_service.count()} chunks")


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    try:
        answer, used_history = rag_service.answer(payload.question, payload.session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ChatResponse(
        answer=answer,
        session_id=payload.session_id,
        used_history_messages=used_history,
    )


@app.delete("/history/{session_id}")
def clear_history(session_id: str) -> dict[str, str]:
    history_store.clear(session_id)
    return {"status": "cleared", "session_id": session_id}
