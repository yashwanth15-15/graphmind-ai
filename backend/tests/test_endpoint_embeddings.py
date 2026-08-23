from fastapi.testclient import TestClient
from backend.app.main import app
import os

client = TestClient(app)

def test_embeddings_endpoint():
    file_path = "sample_test_embeddings.txt"
    with open(file_path, "wb") as f:
        f.write(b"This is a test document. It is short but should be embedded properly.")

    try:
        with open(file_path, "rb") as f:
            response = client.post("/api/v1/documents/embeddings", files={"file": ("sample_test_embeddings.txt", f, "text/plain")})
            
        assert response.status_code == 200
        data = response.json()
        assert data["filename"] == "sample_test_embeddings.txt"
        assert data["total_chunks"] >= 1
        assert data["embedding_dimension"] == 384
        assert len(data["preview"]) >= 1
        assert len(data["preview"][0]["embedding"]) == 384
        assert "doc_id" in data
        assert "chunk_id" in data["preview"][0]
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

if __name__ == "__main__":
    test_embeddings_endpoint()
