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
from backend.app.routing.router import QueryRouter
from backend.app.routing.models import RouteType, RouteDecision
from backend.app.routers.rag import RAGSource
from backend.app.observability.models import RequestMetrics
from backend.app.observability.metrics import estimate_tokens, trace_context
from backend.app.observability.logging import log_request_metrics

router = APIRouter(prefix="/api/v1/query", tags=["Unified Query"])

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

query_router = QueryRouter()

class UnifiedQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's question.")
    top_k: int = Field(5, ge=1, le=20, description="Number of context chunks to retrieve if routed to DOCUMENT.")

class UnifiedQueryResponse(BaseModel):
    query: str
    answer: str
    route_decision: RouteDecision
    sources: List[RAGSource] = []

@router.post("", response_model=UnifiedQueryResponse)
async def unified_query(request: UnifiedQueryRequest, req: Request):
    if not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty"
        )
        
    t_start = time.perf_counter()
    request_id = getattr(req.state, "request_id", "unknown")
    
    try:
        decision = query_router.route_query(request.query)
        
        if decision.route == RouteType.DIRECT:
            # Direct generation without retrieval
            system_prompt = "You are a helpful, general-purpose AI assistant."
            user_prompt = request.query
            
            t_gen_start = time.perf_counter()
            answer = llm_service.generate(system_prompt=system_prompt, user_prompt=user_prompt)
            t_gen_end = time.perf_counter()
            
            gen_latency = (t_gen_end - t_gen_start) * 1000
            total_latency = (time.perf_counter() - t_start) * 1000
            
            est_input = estimate_tokens(system_prompt + user_prompt)
            est_output = estimate_tokens(answer)
            
            metrics = RequestMetrics(
                request_id=request_id,
                route=decision.route.value,
                model=settings.LLM_MODEL,
                retrieved_chunks=0,
                context_size_chars=0,
                estimated_input_tokens=est_input,
                estimated_output_tokens=est_output,
                total_estimated_tokens=est_input + est_output,
                retrieval_latency_ms=0.0,
                generation_latency_ms=gen_latency,
                total_latency_ms=total_latency,
                cache_hit=False
            )
            log_request_metrics(metrics)
            
            return UnifiedQueryResponse(
                query=request.query,
                answer=answer,
                route_decision=decision,
                sources=[]
            )
        else:
            # Document retrieval (RAG)
            trace_context.set({})
            answer, sources = rag_service.query(question=request.query, top_k=request.top_k)
            internal_metrics = trace_context.get()
            
            total_latency = (time.perf_counter() - t_start) * 1000
            
            est_input = estimate_tokens(internal_metrics.get("system_prompt", "") + internal_metrics.get("user_prompt", ""))
            est_output = estimate_tokens(answer)
            
            metrics = RequestMetrics(
                request_id=request_id,
                route=decision.route.value,
                model=settings.LLM_MODEL,
                retrieved_chunks=internal_metrics.get("retrieved_chunks", 0),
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
            
            return UnifiedQueryResponse(
                query=request.query,
                answer=answer,
                route_decision=decision,
                sources=[RAGSource(**s) for s in sources]
            )
            
    except Exception as e:
        if "Failed to communicate with local LLM" in str(e):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(e)
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during query processing: {str(e)}"
        )
