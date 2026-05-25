import requests
import json
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from langchain_text_splitters import RecursiveCharacterTextSplitter

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def parse_page(url: str) -> str:
    response = requests.get(url, headers=HEADERS, timeout=10)
    response.encoding = "utf-8"
    if response.status_code != 200:
        return ""
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
    return "\n".join(line for line in lines if line)

def get_all_links(url: str, base_url: str) -> list:
    response = requests.get(url, headers=HEADERS, timeout=10)
    response.encoding = "utf-8"
    soup = BeautifulSoup(response.text, "html.parser")
    links = []
    for a_tag in soup.find_all("a", href=True):
        full_url = urljoin(url, a_tag["href"])
        if full_url.startswith("https://guide.kaspi.kz"):  # ← вот это
            links.append(full_url)
    return list(set(links))

def parse_entire_site(start_url: str, max_pages: int = 10) -> list:
    visited = set()
    to_visit = [start_url]
    documents = []
    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        print(f"Парсим ({len(visited)+1}/{max_pages}): {url}")
        try:
            text = parse_page(url)
            if len(text) < 100:
                print("  → пропускаем (мало контента)")
                visited.add(url)
                continue
            documents.append({"url": url, "text": text})
            visited.add(url)
            for link in get_all_links(url, start_url):
                if link not in visited:
                    to_visit.append(link)
        except Exception as e:
            print(f"  → Ошибка: {e}")
            visited.add(url)
    return documents

def chunk_documents(documents: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = []
    for doc in documents:
        for i, part in enumerate(splitter.split_text(doc["text"])):
            chunks.append({
                "text": part,
                "source": doc["url"],
                "chunk_id": i
            })
    return chunks

if __name__ == "__main__":
    print("Шаг 1: Парсинг...\n")
    docs = parse_entire_site("https://guide.kaspi.kz/client/ru", max_pages=100)
    print(f"\nСобрано страниц: {len(docs)}")

    print("\nШаг 2: Chunking...")
    chunks = chunk_documents(docs)
    print(f"Всего чанков: {len(chunks)}")

    # Сохраняем в файл
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print("\n✅ Сохранено в chunks.json")
    print(f"\nПример чанка:\n{chunks[0]['text'][:300]}")