import os
import re
import json
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import PromptTemplate          # ФИХ 1: добавили PromptTemplate
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationalRetrievalChain

load_dotenv()

VECTORSTORE_PATH = "kaspi_chroma"
BASE_URL = "https://guide.kaspi.kz/client/ru"


# ФИХ 2: get_content теперь возвращает None при ошибке, а не битый response
def get_content(url: str) -> requests.Response | None:
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            return response
        else:
            print(f"[WARN] Ошибка {response.status_code} при запросе: {url}")
            return None
    except requests.RequestException as e:
        print(f"[ERROR] Не удалось подключиться к {url}: {e}")
        return None


def get_url_every_page(url: str) -> set:
    response = get_content(url)

    # ФИХ 3: проверяем что response не None перед использованием
    if response is None:
        print(f"[WARN] Не удалось получить ссылки с {url}")
        return set()

    soup = BeautifulSoup(response.text, 'html.parser')
    links = []

    for div in soup.find_all('div', class_='content__sidebar'):
        for a in div.find_all('a', href=True):
            href = a['href']
            if href.startswith('http'):
                links.append(href)
            else:
                links.append("https://guide.kaspi.kz" + href)

    # ФИХ 4: убрали мёртвый код, который был после return
    return set(links)


def get_content_main(url: str) -> str:
    response = get_content(url)

    # ФИХ 5: проверяем response перед парсингом
    if response is None:
        return ""

    soup = BeautifulSoup(response.text, 'html.parser')
    nuxt_data = soup.find('script', {'id': '__NUXT_DATA__'})

    # ФИХ 6: проверяем что __NUXT_DATA__ вообще есть на странице
    if nuxt_data is None or not nuxt_data.string:
        print(f"[WARN] Нет __NUXT_DATA__ на странице: {url}")
        return ""

    try:
        data = json.loads(nuxt_data.string)
    except json.JSONDecodeError as e:
        print(f"[ERROR] Не удалось распарсить JSON на {url}: {e}")
        return ""

    result = []
    seen = set()

    for item in data:
        if not isinstance(item, dict):
            continue
        if 'title' not in item or 'content' not in item:
            continue

        title = item['title']
        content = item['content']

        if isinstance(title, int):
            title = data[title]
        if isinstance(content, int):
            content = data[content]

        if not isinstance(title, str) or not isinstance(content, str):
            continue
        if '<' not in content:
            continue
        if title in seen:
            continue

        seen.add(title)
        answer = BeautifulSoup(content, 'html.parser').get_text(separator=' ', strip=True)
        result.append(f"Вопрос: {title}\nОтвет: {answer}")

    return "\n---\n".join(result)


def get_all_content(base_url: str) -> str:
    links = get_url_every_page(base_url)

    if not links:
        print("[WARN] Список ссылок пустой!")
        return ""

    all_results = []

    for link in links:
        # ФИХ 7: каждая страница в try/except — одна сломанная не убьёт всё
        try:
            content = get_content_main(link)
            if content:
                all_results.append(content)
                print(f"[OK] Спарсили: {link}")
        except Exception as e:
            print(f"[ERROR] Пропускаем {link}: {e}")
            continue

    return "\n---\n".join(all_results)


def get_vectorstore(base_url: str) -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    vectorstore = Chroma(
        persist_directory=VECTORSTORE_PATH,
        embedding_function=embeddings
    )

    if vectorstore._collection.count() == 0:
        print("[INFO] Векторная база пустая — начинаем парсинг...")
        raw_text = get_all_content(base_url)

        if not raw_text:
            raise ValueError("Не удалось получить контент для базы знаний!")

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_text(raw_text)
        docs = [Document(page_content=chunk) for chunk in chunks]

        vectorstore.add_documents(docs)
        print(f"[INFO] Добавлено {len(docs)} чанков в базу.")
    else:
        print(f"[INFO] База уже загружена: {vectorstore._collection.count()} чанков.")

    return vectorstore


def build_rag_chain(retriever) -> ConversationalRetrievalChain:
    llm = ChatOpenRouter(
        model="nvidia/nemotron-3-super-120b-a12b:free",
        temperature=0.5,
    )

    memory = ConversationBufferWindowMemory(
        k=5,
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # ФИХ 8: PromptTemplate теперь импортирован и работает
    prompt = PromptTemplate(
        input_variables=["context", "question", "chat_history"],
        template="""
Ты — профессиональный и дружелюбный агент поддержки клиентов Kaspi.kz.
Твоя цель — быстро, вежливо и точно отвечать на вопросы пользователей по сервисам Kaspi.

База знаний:
{context}

История диалога:
{chat_history}

Правила поведения:
1. Тон: Вежливый, эмпатичный, профессиональный, но не слишком формальный. Простой русский язык.
2. Лаконичность: Отвечай по делу. Если ответ требует шагов — нумеруй их.
3. Неизвестность: Если ответа нет в базе — не выдумывай. Скажи: «Извините, у меня нет такой информации. Рекомендую обратиться в поддержку Kaspi по номеру 8-727-357-77-77».
4. Безопасность: Никогда не запрашивай и не передавай пароли, коды из SMS, данные карт.
5. Приветствие: Если пользователь просто поздоровался — ответь приветствием и предложи темы помощи.

Если вопрос — приветствие (привет, здравствуйте и т.п.), ответь:
«Здравствуйте! Чем могу помочь вам сегодня? Я могу помочь с:
- Kaspi Pay и переводами
- Kaspi Магазин и заказами
- Kaspi Кредит и рассрочкой
- Kaspi Депозит
- Другими вопросами по сервисам Kaspi»

Вопрос пользователя: {question}

Ответ:"""
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=False,
        verbose=False
    )
    return chain


def format_bold(text: str) -> str:
    return re.sub(r'\*\*(.*?)\*\*', r'\033[1m\1\033[0m', text)


# ФИХ 9: весь запуск теперь внутри main() и защищён if __name__ == "__main__"
def main():
    print("[INFO] Загружаем векторную базу...")
    vectorstore = get_vectorstore(BASE_URL)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

    print("[INFO] Строим цепочку...")
    chain = build_rag_chain(retriever)

    print("\n Kaspi AI Ассистент готов! (введите 'выход' для выхода)\n")

    while True:
        question = input("Вопрос: ").strip()

        if question.lower() in ("выход", "exit", "quit"):
            print("До свидания!")
            break
        if not question:
            continue

        try:
            result = chain.invoke(question)
            answer = format_bold(result['answer'])
            print(f"\nОтвет: {answer}\n")
        except Exception as e:
            print(f"[ERROR] Ошибка при генерации ответа: {e}\n")


if __name__ == "__main__":
    main()