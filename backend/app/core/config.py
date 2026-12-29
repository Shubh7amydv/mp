"""
Configuration management for EvidenceGuard backend using Pydantic Settings.
"""
import os
from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Application settings
    APP_ENV: str = Field(default="development")
    APP_NAME: str = Field(default="EvidenceGuard")
    APP_VERSION: str = Field(default="1.0.0")
    API_HOST: str = Field(default="127.0.0.1")
    API_PORT: int = Field(default=8000)
    DEBUG: bool = Field(default=False)

    # Storage paths
    DATA_DIR: Path = Field(default=BASE_DIR / "data")
    STORAGE_DIR: Path = Field(default=BASE_DIR / "storage")
    UPLOADS_DIR: Path = Field(default=BASE_DIR / "storage" / "uploads")
    INDEXES_DIR: Path = Field(default=BASE_DIR / "storage" / "indexes")
    METADATA_DIR: Path = Field(default=BASE_DIR / "storage" / "metadata")
    CACHE_DIR: Path = Field(default=BASE_DIR / "storage" / "cache")
    SQLITE_DB_PATH: Path = Field(default=BASE_DIR / "storage" / "metadata" / "evidenceguard.db")

    # Ingestion & Chunking
    CHUNK_SIZE: int = Field(default=500, description="Approximate target character count per chunk")
    CHUNK_OVERLAP: int = Field(default=80, description="Character overlap between consecutive chunks")
    MAX_UPLOAD_SIZE_MB: int = Field(default=25, description="Maximum allowed document size in megabytes")
    ALLOWED_EXTENSIONS: list[str] = Field(default_factory=lambda: [".pdf", ".txt", ".md", ".docx"])

    # Retrieval & Vector Store
    EMBEDDING_PROVIDER: Literal["sentence_transformers", "fallback"] = Field(
        default="sentence_transformers",
        description="Use neural sentence-transformers or lightweight deterministic hashing fallback"
    )
    EMBEDDING_MODEL: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    VECTOR_STORE_TYPE: Literal["faiss", "numpy"] = Field(default="faiss")
    TOP_K: int = Field(default=5, description="Default number of passages to retrieve")
    SIMILARITY_THRESHOLD: float = Field(default=0.35, description="Minimum cosine similarity for evidence candidate")

    # Generation
    GENERATION_PROVIDER: Literal["extractive", "ollama", "openai"] = Field(default="extractive")
    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434")
    OLLAMA_MODEL: str = Field(default="llama3.2:latest")
    OPENAI_API_KEY: str | None = Field(default=None)
    OPENAI_MODEL: str = Field(default="gpt-4o-mini")
    OPENAI_BASE_URL: str = Field(default="https://api.openai.com/v1")

    # Verification & Abstention
    VERIFIER_MODE: Literal["hybrid", "nli", "fallback"] = Field(default="hybrid")
    NLI_MODEL_NAME: str = Field(default="cross-encoder/nli-deberta-v3-xsmall")
    ENABLE_VERIFICATION: bool = Field(default=True)
    ENABLE_ABSTENTION: bool = Field(default=True)
    ABSTENTION_SUPPORT_THRESHOLD: float = Field(
        default=0.50,
        description="Minimum ratio of supported claims required to provide definitive answer"
    )
    ABSTENTION_RETRIEVAL_THRESHOLD: float = Field(
        default=0.30,
        description="Minimum top-1 similarity score required to attempt an answer"
    )

    def init_directories(self) -> None:
        """Ensure all required filesystem directories exist."""
        for path in [
            self.DATA_DIR,
            self.STORAGE_DIR,
            self.UPLOADS_DIR,
            self.INDEXES_DIR,
            self.METADATA_DIR,
            self.CACHE_DIR,
        ]:
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.init_directories()
