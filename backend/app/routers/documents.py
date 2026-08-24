import hashlib
from fastapi import APIRouter, UploadFile, File, HTTPException, Form, status
from typing import List, Dict, Any, Optional
import io
import pypdf
from pptx import Presentation

from backend.app.core.config import settings
from backend.app.services.chunking import DocumentChunker
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])

embedding_service = LocalEmbeddingService()
qdrant_service = QdrantService(
    location=settings.QDRANT_URL,
    collection_name=settings.QDRANT_COLLECTION
)

def validate_and_extract_file(file: UploadFile, content: bytes) -> str:
    """Validate file presence, size limits, and extension."""
    if not file.filename or not file.filename.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded")

    if len(content) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty (0 bytes)")

    max_bytes = settings.MAX_UPLOAD_FILE_SIZE_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File size exceeds maximum allowed limit of {settings.MAX_UPLOAD_FILE_SIZE_MB}MB"
        )

    file_ext = file.filename.split(".")[-1].lower()
    if file_ext not in ["txt", "pdf", "pptx"]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported file type: {file_ext}")

    return file_ext

def parse_document_content(file_ext: str, content: bytes) -> List[Dict[str, Any]]:
    """Parse text from TXT, PDF, or PPTX byte content."""
    extracted_data = []
    try:
        if file_ext == "txt":
            text = content.decode("utf-8", errors="ignore")
            extracted_data.append({
                "page_number": 1,
                "text": text,
                "metadata": {"type": "txt"}
            })

        elif file_ext == "pdf":
            pdf_file = io.BytesIO(content)
            reader = pypdf.PdfReader(pdf_file)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    extracted_data.append({
                        "page_number": i + 1,
                        "text": text,
                        "metadata": {"type": "pdf_page"}
                    })

        elif file_ext == "pptx":
            pptx_file = io.BytesIO(content)
            presentation = Presentation(pptx_file)
            for i, slide in enumerate(presentation.slides):
                text_runs = [shape.text for shape in slide.shapes if hasattr(shape, "text")]
                text = "\n".join(text_runs)
                if text.strip():
                    extracted_data.append({
                        "page_number": i + 1,
                        "text": text,
                        "metadata": {"type": "pptx_slide"}
                    })
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Error processing file: {str(e)}")

    return extracted_data

@router.get("", tags=["Documents"])
async def list_documents():
    """
    List all uniquely indexed documents with aggregate summary metadata.
    """
    docs = qdrant_service.list_indexed_documents()
    return {
        "total_documents": len(docs),
        "documents": docs
    }

@router.get("/{doc_id}", tags=["Documents"])
async def get_document(doc_id: str):
    """
    Retrieve document metadata, chunk statistics, and chunk previews for a specific document.
    """
    doc_meta = qdrant_service.get_document_metadata(doc_id)
    if not doc_meta:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' not found"
        )
    return doc_meta

@router.delete("/{doc_id}", tags=["Documents"])
async def delete_document(doc_id: str):
    """
    Delete all vector points associated with a specific document ID.
    Also invalidates relevant cached query responses.
    """
    deleted_count = qdrant_service.delete_document(doc_id)
    if deleted_count == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' not found"
        )

    # Invalidate cached queries touching this document
    try:
        from backend.app.routers.rag import cache_service as rag_cache
        from backend.app.routers.query import cache_service as query_cache
        rag_cache.invalidate_doc(doc_id)
        query_cache.invalidate_doc(doc_id)
    except Exception as e:
        print(f"Warning: Cache invalidation failed for {doc_id}: {e}")

    return {
        "status": "success",
        "message": f"Document '{doc_id}' deleted successfully",
        "doc_id": doc_id,
        "deleted_chunks": deleted_count
    }

@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    doc_id: Optional[str] = Form(None)
):
    content = await file.read()
    file_ext = validate_and_extract_file(file, content)

    effective_doc_id = doc_id if doc_id else hashlib.md5(f"{file.filename}_{len(content)}".encode("utf-8")).hexdigest()[:16]
    extracted_data = parse_document_content(file_ext, content)

    return {
        "doc_id": effective_doc_id,
        "filename": file.filename,
        "document_type": file_ext,
        "pages": extracted_data
    }

@router.post("/chunks")
async def extract_and_chunk_document(
    file: UploadFile = File(...),
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    doc_id: Optional[str] = Form(None)
):
    content = await file.read()
    file_ext = validate_and_extract_file(file, content)

    effective_doc_id = doc_id if doc_id else hashlib.md5(f"{file.filename}_{len(content)}".encode("utf-8")).hexdigest()[:16]
    extracted_data = parse_document_content(file_ext, content)

    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = chunker.chunk_document(file.filename, file_ext, extracted_data, doc_id=effective_doc_id)

    return {
        "doc_id": effective_doc_id,
        "filename": file.filename,
        "total_extracted_sections": len(extracted_data),
        "total_chunks": len(chunks),
        "chunks": chunks
    }

@router.post("/embeddings")
async def extract_chunk_and_embed_document(
    file: UploadFile = File(...),
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    doc_id: Optional[str] = Form(None)
):
    content = await file.read()
    file_ext = validate_and_extract_file(file, content)

    effective_doc_id = doc_id if doc_id else hashlib.md5(f"{file.filename}_{len(content)}".encode("utf-8")).hexdigest()[:16]
    extracted_data = parse_document_content(file_ext, content)

    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = chunker.chunk_document(file.filename, file_ext, extracted_data, doc_id=effective_doc_id)

    embedded_chunks = embedding_service.embed_chunks(chunks)

    return {
        "doc_id": effective_doc_id,
        "filename": file.filename,
        "total_chunks": len(embedded_chunks),
        "embedding_dimension": embedding_service.embedding_dimension,
        "preview": embedded_chunks[:2] if embedded_chunks else []
    }

@router.post("/index")
async def index_document(
    file: UploadFile = File(...),
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    doc_id: Optional[str] = Form(None)
):
    content = await file.read()
    file_ext = validate_and_extract_file(file, content)

    effective_doc_id = doc_id if doc_id else hashlib.md5(f"{file.filename}_{len(content)}".encode("utf-8")).hexdigest()[:16]
    extracted_data = parse_document_content(file_ext, content)

    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = chunker.chunk_document(file.filename, file_ext, extracted_data, doc_id=effective_doc_id)

    try:
        # Embed all chunks first; if embedding fails, existing document vectors remain untouched in Qdrant
        embedded_chunks = embedding_service.embed_chunks(chunks)

        # Safe re-indexing replacement: purge existing vectors for effective_doc_id and upsert new vectors
        qdrant_service.delete_document(effective_doc_id)
        try:
            from backend.app.routers.rag import cache_service as rag_cache
            from backend.app.routers.query import cache_service as query_cache
            rag_cache.invalidate_doc(effective_doc_id)
            query_cache.invalidate_doc(effective_doc_id)
        except Exception:
            pass

        vectors_stored = qdrant_service.upsert_chunks(embedded_chunks)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error indexing document: {str(e)}"
        )

    return {
        "doc_id": effective_doc_id,
        "filename": file.filename,
        "number_of_chunks": len(embedded_chunks),
        "number_of_vectors_stored": vectors_stored,
        "collection_name": qdrant_service.collection_name
    }

