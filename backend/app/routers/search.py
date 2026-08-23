from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any
from backend.app.core.config import settings
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService

router = APIRouter(prefix="/api/v1/search", tags=["Search"])

embedding_service = LocalEmbeddingService(model_name=settings.EMBEDDING_MODEL)
qdrant_service = QdrantService(
    location=settings.QDRANT_URL,
    collection_name=settings.QDRANT_COLLECTION
)

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The search query.")
    top_k: int = Field(5, ge=1, le=20, description="Number of results to retrieve.")

class SearchResult(BaseModel):
    query: str
    results: List[Dict[str, Any]]

@router.post("", response_model=SearchResult)
async def search_documents(request: SearchRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
        
    # Embed the query
    dummy_chunks = [{"text": request.query}]
    embedded = embedding_service.embed_chunks(dummy_chunks)
    query_vector = embedded[0]["embedding"]
    
    # Search Qdrant
    results = qdrant_service.search(query_vector=query_vector, top_k=request.top_k)
    
    return SearchResult(
        query=request.query,
        results=results
    )
