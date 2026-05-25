# Kaspi RAG Assistant

FastAPI-сервис для RAG-ассистента по материалам Kaspi Guide. Проект больше не является одним маленьким скриптом: код разделен на API, RAG-логику, векторную базу, парсер и историю диалога.

## Что умеет

- Парсит страницы `https://guide.kaspi.kz/client/ru`.
- Делит текст на чанки и сохраняет embeddings в ChromaDB.
- Отвечает через RAG: вопрос -> поиск контекста -> LLM-ответ.
- Хранит историю диалога по `session_id`.
- Запускается как backend через FastAPI.

## Структура

```text
app/
  main.py          # FastAPI endpoints
  rag.py           # prompt + LLM + retrieval flow
  vectorstore.py   # ChromaDB and embeddings
  scraper.py       # Kaspi Guide parser
  history.py       # in-memory chat history
  schemas.py       # API request/response models
  config.py        # .env settings
```

## Запуск

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload
```

После запуска:

- Swagger UI: `http://127.0.0.1:8000/docs`
- Health-check: `GET http://127.0.0.1:8000/health`
- Chat: `POST http://127.0.0.1:8000/chat`

Пример запроса:

```json
{
  "session_id": "demo",
  "question": "Как оплатить покупку через Kaspi?"
}
```

## Технологии

Python, FastAPI, LangChain, ChromaDB, HuggingFace embeddings, OpenRouter, BeautifulSoup.
