from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")
    session_id: str = Field(default="default", description="Conversation id")


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    used_history_messages: int


class HealthResponse(BaseModel):
    status: str
    vectorstore: str
