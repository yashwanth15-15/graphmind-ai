import uuid
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app.core.config import settings
from backend.app.core.services import qdrant_service
from backend.app.routers import documents, search, rag, query

app = FastAPI(
    title="GraphMind AI API",
    description="Backend API for Agentic GraphRAG Knowledge Platform",
    version="0.1.0",
    docs_url="/docs" if settings.DEBUG or settings.ENVIRONMENT != "production" else None,
    redoc_url="/redoc" if settings.DEBUG or settings.ENVIRONMENT != "production" else None,
)

# CORS setup with configurable origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_request_id_header(request: Request, call_next):
    request_id = uuid.uuid4().hex
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response

@app.get("/health", tags=["System"])
def health_check():
    """
    Health check endpoint to verify the API is running (Liveness probe).
    """
    return {"status": "ok", "message": "GraphMind AI backend is running."}

@app.get("/health/ready", tags=["System"])
def health_ready():
    """
    Readiness check endpoint verifying backend and core dependency status.
    """
    qdrant_ready = False
    try:
        qdrant_service.client.get_collections()
        qdrant_ready = True
    except Exception:
        qdrant_ready = False

    return {
        "status": "ready" if qdrant_ready else "degraded",
        "services": {
            "api": "online",
            "qdrant": "ready" if qdrant_ready else "unavailable",
            "llm_provider": settings.LLM_PROVIDER,
            "llm_model": settings.LLM_MODEL
        }
    }

app.include_router(documents.router)
app.include_router(search.router)
app.include_router(rag.router)
app.include_router(query.router)
