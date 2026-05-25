import json
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


def fetch_text(url: str) -> str:
    response = requests.get(url, headers=HEADERS, timeout=12)
    response.encoding = "utf-8"
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
    return "\n".join(line for line in lines if line)


def collect_links(start_url: str, limit: int = 100) -> list[str]:
    response = requests.get(start_url, headers=HEADERS, timeout=12)
    response.encoding = "utf-8"
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    links = {start_url}
    for tag in soup.find_all("a", href=True):
        full_url = urljoin(start_url, tag["href"])
        if full_url.startswith("https://guide.kaspi.kz"):
            links.add(full_url)
        if len(links) >= limit:
            break
    return sorted(links)


def load_documents(start_url: str, max_pages: int = 100) -> list[Document]:
    docs: list[Document] = []
    for url in collect_links(start_url, limit=max_pages):
        try:
            text = fetch_text(url)
        except requests.RequestException:
            continue
        if len(text) < 120:
            continue
        docs.append(Document(page_content=text, metadata={"source": url}))
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=650,
        chunk_overlap=90,
        separators=["\n\n", "\n", ".", " "]
    )
    return splitter.split_documents(docs)


def export_chunks(start_url: str, output_path: str = "chunks.json", max_pages: int = 100) -> int:
    chunks = split_documents(load_documents(start_url, max_pages=max_pages))
    data = [
        {"text": doc.page_content, "source": doc.metadata.get("source", "")}
        for doc in chunks
    ]
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    return len(data)
