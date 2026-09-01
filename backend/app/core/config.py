from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Environment & Server
    ENVIRONMENT: str = "development"
    DEBUG: bool = False
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # CORS Configuration (comma-separated list of allowed origins)
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    # LLM Configuration
    LLM_PROVIDER: str = "ollama"
    LLM_MODEL: str = "qwen2.5:3b"
    LLM_TEMPERATURE: float = 0.0
    LLM_NUM_PREDICT: int = 1024
    OLLAMA_URL: str = "http://localhost:11434"

    # Embedding Configuration
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Qdrant Configuration
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION: str = "graphmind_documents"
    
    # RAG Context & Retrieval Configuration
    MAX_CONTEXT_CHARS: int = 6000
    SCORE_THRESHOLD: float = 0.2
    
    # Document Upload & Ingestion Configuration
    MAX_UPLOAD_FILE_SIZE_MB: int = 50

    # ---------------------------------------------------------------------------
    # Hybrid Retrieval Configuration
    # ---------------------------------------------------------------------------
    # Master switch: enable BM25 + RRF + diversity on top of dense retrieval
    HYBRID_RETRIEVAL_ENABLED: bool = True
    # Enable BM25 keyword retrieval path
    BM25_ENABLED: bool = True
    # Candidate pool size per retriever (dense + BM25) before RRF fusion
    BM25_CANDIDATE_K: int = 20
    # Okapi BM25 parameters (k1: term saturation, b: length normalization)
    BM25_K1: float = 1.5
    BM25_B: float = 0.75
    # RRF smoothing constant k (Cormack et al. 2009 default = 60)
    RRF_K: int = 60
    # Enable document-level diversity post-filter
    DIVERSITY_ENABLED: bool = True
    # Maximum chunks any single document contributes per round-robin pass
    DIVERSITY_MAX_CHUNKS_PER_DOC: int = 3
    # Retrieve (top_k * multiplier) candidates before diversity for multi-doc strategies
    DIVERSITY_CANDIDATE_MULTIPLIER: int = 3

    # ---------------------------------------------------------------------------
    # Cross-Encoder Reranker & Context Compression Configuration
    # ---------------------------------------------------------------------------
    # Disabled by default in production; preserved for experimental benchmarking
    RERANKER_ENABLED: bool = False
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_CANDIDATE_N: int = 20
    COMPRESSION_ENABLED: bool = False
    COMPRESSION_MAX_CHUNK_CHARS: int = 1200

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def cors_origins_list(self) -> List[str]:
        """Parses comma-separated CORS_ORIGINS into a trimmed list."""
        if not self.CORS_ORIGINS:
            return ["http://localhost:5173", "http://127.0.0.1:5173"]
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

settings = Settings()
