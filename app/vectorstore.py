from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from .config import Settings
from .scraper import load_documents, split_documents


class VectorStoreService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
        self.store = Chroma(
            persist_directory=settings.vectorstore_path,
            embedding_function=self.embeddings,
        )

    def count(self) -> int:
        return self.store._collection.count()

    def ensure_ready(self) -> None:
        if self.count() > 0:
            return
        documents = load_documents(self.settings.base_url)
        chunks = split_documents(documents)
        if not chunks:
            raise RuntimeError("Не удалось собрать данные для базы знаний Kaspi.")
        self.store.add_documents(chunks)

    def retriever(self):
        return self.store.as_retriever(search_kwargs={"k": self.settings.retriever_k})

    @staticmethod
    def format_docs(docs: list[Document]) -> str:
        return "\n\n---\n\n".join(doc.page_content for doc in docs)
