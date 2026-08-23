from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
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
    doc_id: Optional[str] = Field(None, description="Optional document ID filter.")
    source: Optional[str] = Field(None, description="Optional source filename filter.")
    document_type: Optional[str] = Field(None, description="Optional document type filter.")
    filter_conditions: Optional[Dict[str, Any]] = Field(None, description="Optional raw metadata filter dictionary.")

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
    
    filters = {}
    if request.filter_conditions:
        filters.update(request.filter_conditions)
    if request.doc_id:
        filters["doc_id"] = request.doc_id
    if request.source:
        filters["source"] = request.source
    if request.document_type:
        filters["document_type"] = request.document_type

    # Search Qdrant
    results = qdrant_service.search(
        query_vector=query_vector,
        top_k=request.top_k,
        filter_conditions=filters if filters else None
    )
    
    return SearchResult(
        query=request.query,
        results=results
    )

