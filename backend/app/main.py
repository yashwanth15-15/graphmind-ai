from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routers import documents, search, rag, query

app = FastAPI(
    title="GraphMind AI API",
    description="Backend API for Agentic GraphRAG Knowledge Platform",
    version="0.1.0",
)

# CORS setup for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"], # Vite default port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

import uuid
from fastapi import Request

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
    Health check endpoint to verify the API is running.
    """
    return {"status": "ok", "message": "GraphMind AI backend is running."}

app.include_router(documents.router)
app.include_router(search.router)
app.include_router(rag.router)
app.include_router(query.router)
