from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

from backend.app.core.config import settings
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.ollama_service import OllamaService
from backend.app.rag.service import RAGService
from backend.app.routing.router import QueryRouter
from backend.app.routing.models import RouteType, RouteDecision
from backend.app.routers.rag import RAGSource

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
async def unified_query(request: UnifiedQueryRequest):
    if not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty"
        )
        
    try:
        decision = query_router.route_query(request.query)
        
        if decision.route == RouteType.DIRECT:
            # Direct generation without retrieval
            system_prompt = "You are a helpful, general-purpose AI assistant."
            user_prompt = request.query
            answer = llm_service.generate(system_prompt=system_prompt, user_prompt=user_prompt)
            return UnifiedQueryResponse(
                query=request.query,
                answer=answer,
                route_decision=decision,
                sources=[]
            )
        else:
            # Document retrieval (RAG)
            answer, sources = rag_service.query(question=request.query, top_k=request.top_k)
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
