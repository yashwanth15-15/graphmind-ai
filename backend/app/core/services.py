"""
Centralized shared service providers for GraphMind AI backend.
Ensures singletons are initialized exactly once per application process.
"""
from backend.app.core.config import settings
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService
from backend.app.cache.service import InMemoryCache
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.ollama_service import OllamaService
from backend.app.rag.service import RAGService

# Core Shared Service Singletons
embedding_service = LocalEmbeddingService(model_name=settings.EMBEDDING_MODEL)
qdrant_service = QdrantService(
    location=settings.QDRANT_URL,
    collection_name=settings.QDRANT_COLLECTION,
    api_key=settings.QDRANT_API_KEY
)
cache_service = InMemoryCache(max_size=1000)
from backend.app.services.memory import SessionMemoryManager
memory_manager = SessionMemoryManager()

# Retrieval, LLM, and RAG Pipeline Singletons
retrieval_service = RetrievalService(qdrant_service=qdrant_service)
llm_service = OllamaService(
    model_name=settings.LLM_MODEL,
    temperature=settings.LLM_TEMPERATURE,
    num_predict=settings.LLM_NUM_PREDICT,
    host=settings.OLLAMA_URL
)
rag_service = RAGService(
    embedding_service=embedding_service,
    retrieval_service=retrieval_service,
    llm_service=llm_service,
    score_threshold=settings.SCORE_THRESHOLD,
    max_context_chars=settings.MAX_CONTEXT_CHARS
)
