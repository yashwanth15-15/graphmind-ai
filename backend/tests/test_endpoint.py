from fastapi.testclient import TestClient
from backend.app.main import app
import os

client = TestClient(app)

def test_chunking_endpoint():
    file_path = "sample_test_chunking.txt"
    with open(file_path, "wb") as f:
        f.write(b"This is a sample document that we will upload to test chunking. " * 20)

    try:
        with open(file_path, "rb") as f:
            response = client.post("/api/v1/documents/chunks", files={"file": ("sample_test_chunking.txt", f, "text/plain")})
            
        assert response.status_code == 200
        data = response.json()
        assert data["filename"] == "sample_test_chunking.txt"
        assert data["total_extracted_sections"] >= 1
        assert data["total_chunks"] >= 1
        assert len(data["chunks"]) == data["total_chunks"]
        assert "chunk_id" in data["chunks"][0]
        assert "doc_id" in data
        assert "text" in data["chunks"][0]
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

if __name__ == "__main__":
    test_chunking_endpoint()
