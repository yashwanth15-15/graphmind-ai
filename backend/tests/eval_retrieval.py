import json
import os
from typing import List, Dict, Any

from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService
from backend.app.services.chunking import DocumentChunker

def index_test_data(embedding_service: LocalEmbeddingService, qdrant_service: QdrantService):
    file_path = "backend/tests/data/eval_doc.txt"
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
        
    extracted_data = [{"page_number": 1, "text": text, "metadata": {"type": "txt"}}]
    
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
    chunks = chunker.chunk_document("eval_doc.txt", "txt", extracted_data)
    
    embedded_chunks = embedding_service.embed_chunks(chunks)
    qdrant_service.upsert_chunks(embedded_chunks)
    print(f"Indexed {len(embedded_chunks)} chunks for evaluation.")

def calculate_metrics(results: List[Dict[str, Any]], expected_source: str, expected_keywords: List[str], k: int) -> bool:
    if not expected_source:
        # If no expected source, any empty result is a hit?
        # Actually, for absent info, we just want to see what Qdrant returns.
        # But this evaluation is for retrieval recall. If absent, skip hit calculation or assume hit if no high scores.
        # Let's say if expected_source is None, we return True if top k doesn't hit threshold, but we'll measure purely recall here.
        return True
        
    top_k_results = results[:k]
    
    for res in top_k_results:
        if res.get("source") == expected_source:
            text = res.get("text", "").lower()
            if all(kw.lower() in text for kw in expected_keywords):
                return True
    return False

def evaluate():
    embedding_service = LocalEmbeddingService()
    # Using a separate collection for eval to not pollute main
    qdrant_service = QdrantService(collection_name="eval_graphmind_documents")
    
    index_test_data(embedding_service, qdrant_service)
    
    with open("backend/tests/data/rag_eval.json", "r", encoding="utf-8") as f:
        eval_data = json.load(f)
        
    total_valid_questions = 0
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    
    thresholds_to_test = [0.0, 0.2, 0.3, 0.4]
    print("\n--- Retrieval Evaluation ---")
    
    for threshold in thresholds_to_test:
        print(f"\nEvaluating with Threshold: {threshold}")
        t_hits_at_1, t_hits_at_3, t_hits_at_5 = 0, 0, 0
        t_valid = 0
        
        for item in eval_data:
            question = item["question"]
            expected_source = item["expected_source"]
            expected_keywords = item["expected_keywords"]
            
            if not expected_source:
                continue # Skip absent questions for recall metric
                
            t_valid += 1
            
            embedded = embedding_service.embed_chunks([{"text": question}])
            query_vector = embedded[0]["embedding"]
            
            # Fetch top 5
            results = qdrant_service.search(query_vector=query_vector, top_k=5)
            
            # Apply threshold
            valid_results = [r for r in results if r.get("score", 0) >= threshold]
            
            if calculate_metrics(valid_results, expected_source, expected_keywords, 1):
                t_hits_at_1 += 1
            if calculate_metrics(valid_results, expected_source, expected_keywords, 3):
                t_hits_at_3 += 1
            if calculate_metrics(valid_results, expected_source, expected_keywords, 5):
                t_hits_at_5 += 1
                
        print(f"Hit@1: {t_hits_at_1}/{t_valid} ({(t_hits_at_1/t_valid)*100:.1f}%)")
        print(f"Hit@3: {t_hits_at_3}/{t_valid} ({(t_hits_at_3/t_valid)*100:.1f}%)")
        print(f"Hit@5: {t_hits_at_5}/{t_valid} ({(t_hits_at_5/t_valid)*100:.1f}%)")

if __name__ == "__main__":
    evaluate()
