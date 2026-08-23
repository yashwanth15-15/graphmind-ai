from fastapi.testclient import TestClient
from unittest.mock import patch
import os
from backend.app.main import app
from backend.app.services.vector_store import QdrantService

client = TestClient(app)

def test_full_pipeline():
    in_memory_qdrant = QdrantService(location=":memory:", collection_name="graphmind_documents", vector_size=384)
    with patch("backend.app.routers.documents.qdrant_service", in_memory_qdrant), \
         patch("backend.app.routers.search.qdrant_service", in_memory_qdrant):
        # 1. Index document
        file_path = "sample_index.txt"
        with open(file_path, "wb") as f:
            f.write(b"GraphMind AI uses Qdrant for vector similarity search.")

        try:
            with open(file_path, "rb") as f:
                index_response = client.post("/api/v1/documents/index", files={"file": ("sample_index.txt", f, "text/plain")})

            assert index_response.status_code == 200
            index_data = index_response.json()
            assert index_data["number_of_vectors_stored"] > 0

            # 2. Search document
            search_payload = {
                "query": "What database does GraphMind use for search?",
                "top_k": 2
            }
            search_response = client.post("/api/v1/search", json=search_payload)
            assert search_response.status_code == 200
            search_data = search_response.json()
            assert len(search_data.get("results", [])) > 0
        finally:
            if os.path.exists(file_path):
                os.remove(file_path)

if __name__ == "__main__":
    test_full_pipeline()
