from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # LLM Configuration
    LLM_PROVIDER: str = "ollama"
    LLM_MODEL: str = "qwen2.5:3b"
    LLM_TEMPERATURE: float = 0.0
    LLM_NUM_PREDICT: int = 256

    # Embedding Configuration
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Qdrant Configuration
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION: str = "graphmind_documents"
    
    # RAG Context & Retrieval Configuration
    MAX_CONTEXT_CHARS: int = 2000
    SCORE_THRESHOLD: float = 0.3
    
    # Document Upload & Ingestion Configuration
    MAX_UPLOAD_FILE_SIZE_MB: int = 50

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()
