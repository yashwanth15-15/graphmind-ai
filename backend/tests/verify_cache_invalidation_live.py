import time
from fastapi.testclient import TestClient
from unittest.mock import patch

from backend.app.main import app
from backend.app.core.services import cache_service

client = TestClient(app)

def run_verification():
    print("==================================================")
    print("LIVE CACHE INVALIDATION VERIFICATION")
    print("==================================================")
    
    # Reset cache
    cache_service.clear()
    
    with patch("backend.app.routers.query.rag_service.query") as mock_query:
        # Mock returns different answers to trace when RAG executes vs when cache returns the answer
        mock_query.side_effect = [
            ("Grounded Answer Version 1", [{"source": "company_report.txt", "doc_id": "doc_company_01", "score": 0.9}]),
            ("Grounded Answer Version 2", [{"source": "company_report.txt", "doc_id": "doc_company_01", "score": 0.9}]),
        ]
        
        # 1. Query A -> cache miss
        print("\n1. Sending Query A (Global query) for the first time...")
        res1 = client.post("/api/v1/query", json={"query": "What is the history of Acme Robotics?", "doc_id": None})
        print(f"   Status: {res1.status_code}")
        print(f"   Answer: {res1.json()['answer']}")
        print(f"   RAG execution count: {mock_query.call_count} (Expected: 1 - Cache Miss)")
        assert res1.json()['answer'] == "Grounded Answer Version 1"
        assert mock_query.call_count == 1
        
        # 2. same Query A -> cache hit
        print("\n2. Sending same Query A again...")
        res2 = client.post("/api/v1/query", json={"query": "What is the history of Acme Robotics?", "doc_id": None})
        print(f"   Status: {res2.status_code}")
        print(f"   Answer: {res2.json()['answer']}")
        print(f"   RAG execution count: {mock_query.call_count} (Expected: 1 - Cache Hit)")
        assert res2.json()['answer'] == "Grounded Answer Version 1"
        assert mock_query.call_count == 1
        
        # 3. Document lifecycle change (modify/re-index/delete)
        # Simulate document modification/upload by calling invalidate_doc on "doc_company_01"
        print("\n3. Document lifecycle change: Document 'doc_company_01' is updated/re-indexed.")
        cache_service.invalidate_doc("doc_company_01")
        print("   Invalidation triggered.")
        
        # 4. same Query A -> cache miss / regenerated answer
        print("\n4. Sending same Query A again after document modification...")
        res3 = client.post("/api/v1/query", json={"query": "What is the history of Acme Robotics?", "doc_id": None})
        print(f"   Status: {res3.status_code}")
        print(f"   Answer: {res3.json()['answer']}")
        print(f"   RAG execution count: {mock_query.call_count} (Expected: 2 - Cache Miss / Regenerated Answer)")
        assert res3.json()['answer'] == "Grounded Answer Version 2"
        assert mock_query.call_count == 2

    print("\n==================================================")
    print("VERIFICATION SUCCESSFUL: GLOBAL CACHE INVALIDATION WORKS CORRECTLY")
    print("==================================================")

if __name__ == "__main__":
    run_verification()
