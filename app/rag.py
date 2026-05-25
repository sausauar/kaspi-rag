from langchain_core.prompts import PromptTemplate
from langchain_openrouter import ChatOpenRouter

from .config import Settings
from .history import ChatHistoryStore
from .vectorstore import VectorStoreService

PROMPT = PromptTemplate.from_template(
    """
Ты дружелюбный ассистент поддержки Kaspi.kz. Отвечай простым русским языком.
Используй только факты из базы знаний. Если информации нет, честно скажи, что не знаешь,
и предложи обратиться в поддержку Kaspi.

База знаний:
{context}

История диалога:
{history}

Вопрос пользователя: {question}

Ответ:
""".strip()
)


class RagService:
    def __init__(self, settings: Settings, vectorstore: VectorStoreService, history: ChatHistoryStore) -> None:
        self.settings = settings
        self.vectorstore = vectorstore
        self.history = history
        self.llm = ChatOpenRouter(
            model=settings.openrouter_model,
            temperature=0.35,
            api_key=settings.openrouter_api_key or None,
        )

    def answer(self, question: str, session_id: str) -> tuple[str, int]:
        history_items = self.history.get(session_id)
        docs = self.vectorstore.retriever().invoke(question)
        prompt = PROMPT.format(
            context=self.vectorstore.format_docs(docs),
            history=self.history.format(history_items),
            question=question,
        )
        result = self.llm.invoke(prompt)
        answer = getattr(result, "content", str(result)).strip()
        self.history.add_turn(session_id, question, answer)
        return answer, len(history_items)
