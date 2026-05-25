from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_model: str = Field(default="nvidia/nemotron-3-super-120b-a12b:free", alias="OPENROUTER_MODEL")
    base_url: str = Field(default="https://guide.kaspi.kz/client/ru", alias="BASE_URL")
    vectorstore_path: str = Field(default="kaspi_chroma", alias="VECTORSTORE_PATH")
    embedding_model: str = Field(default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", alias="EMBEDDING_MODEL")
    retriever_k: int = Field(default=8, alias="RETRIEVER_K")
    history_limit: int = Field(default=8, alias="HISTORY_LIMIT")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
