from fastapi import APIRouter, HTTPException, status, Request
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import time

from backend.app.core.config import settings
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.ollama_service import OllamaService
from backend.app.rag.service import RAGService
from backend.app.observability.models import RequestMetrics
from backend.app.observability.metrics import estimate_tokens, trace_context
from backend.app.observability.logging import log_request_metrics

import hashlib
from backend.app.cache.service import InMemoryCache

router = APIRouter(prefix="/api/v1/rag", tags=["RAG"])

# Initialize services using config
embedding_service = LocalEmbeddingService(model_name=settings.EMBEDDING_MODEL)
qdrant_service = QdrantService(
    location=settings.QDRANT_URL,
    collection_name=settings.QDRANT_COLLECTION
)
retrieval_service = RetrievalService(qdrant_service=qdrant_service)
llm_service = OllamaService(model_name=settings.LLM_MODEL)

rag_service = RAGService(
    embedding_service=embedding_service,
    retrieval_service=retrieval_service,
    llm_service=llm_service
)

cache_service = InMemoryCache()

def get_cache_key(query: str, top_k: int, doc_id: Optional[str] = None, filter_conditions: Optional[Dict[str, Any]] = None) -> str:
    return hashlib.md5(f"rag:{query}:{top_k}:{doc_id}:{filter_conditions}".encode()).hexdigest()

class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's question to be answered via RAG.")
    top_k: int = Field(5, ge=1, le=20, description="Number of context chunks to retrieve.")
    doc_id: Optional[str] = Field(None, description="Optional doc_id filter.")
    filter_conditions: Optional[Dict[str, Any]] = Field(None, description="Optional metadata filter conditions.")

class RAGSource(BaseModel):
    source: str
    doc_id: Optional[str] = None
    chunk_id: Optional[str] = None
    page_number: Optional[int] = None
    chunk_index: Optional[int] = None
    score: Optional[float] = None
    document_type: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

class RAGQueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[RAGSource]

@router.post("/query", response_model=RAGQueryResponse)
async def query_rag(request: RAGQueryRequest, req: Request):
    if not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty"
        )
        
    t_start = time.perf_counter()
    request_id = getattr(req.state, "request_id", "unknown")
    
    cache_key = get_cache_key(request.query, request.top_k, request.doc_id, request.filter_conditions)
    cached_response = cache_service.get(cache_key)
    
    if cached_response:
        total_latency = (time.perf_counter() - t_start) * 1000
        metrics = RequestMetrics(
            request_id=request_id,
            route="DOCUMENT",
            model=settings.LLM_MODEL,
            retrieved_chunks=len(cached_response.sources),
            selected_chunks=len(cached_response.sources),
            context_size_chars=0,
            estimated_input_tokens=0,
            estimated_output_tokens=0,
            total_estimated_tokens=0,
            retrieval_latency_ms=0.0,
            generation_latency_ms=0.0,
            total_latency_ms=total_latency,
            cache_hit=True
        )
        log_request_metrics(metrics)
        return cached_response
    
    try:
        trace_context.set({})
        filters = {}
        if request.filter_conditions:
            filters.update(request.filter_conditions)
        if request.doc_id:
            filters["doc_id"] = request.doc_id

        answer, sources = rag_service.query(
            question=request.query,
            top_k=request.top_k,
            filter_conditions=filters if filters else None
        )
        internal_metrics = trace_context.get()
        
        total_latency = (time.perf_counter() - t_start) * 1000
        
        est_input = estimate_tokens(internal_metrics.get("system_prompt", "") + internal_metrics.get("user_prompt", ""))
        est_output = estimate_tokens(answer)
        
        metrics = RequestMetrics(
            request_id=request_id,
            route="DOCUMENT",
            model=settings.LLM_MODEL,
            retrieved_chunks=internal_metrics.get("retrieved_chunks", 0),
            selected_chunks=internal_metrics.get("selected_chunks", len(sources)),
            context_size_chars=internal_metrics.get("context_size_chars", 0),
            estimated_input_tokens=est_input,
            estimated_output_tokens=est_output,
            total_estimated_tokens=est_input + est_output,
            retrieval_latency_ms=internal_metrics.get("retrieval_latency_ms", 0.0),
            generation_latency_ms=internal_metrics.get("generation_latency_ms", 0.0),
            total_latency_ms=total_latency,
            cache_hit=False
        )
        log_request_metrics(metrics)
        
        response = RAGQueryResponse(
            query=request.query,
            answer=answer,
            sources=[RAGSource(**s) for s in sources]
        )
        cache_service.set(cache_key, response, doc_id=request.doc_id)
        return response
    except HTTPException:
        raise
    except Exception as e:
        if "Failed to communicate with local LLM" in str(e):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(e)
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during RAG processing: {str(e)}"
        )

