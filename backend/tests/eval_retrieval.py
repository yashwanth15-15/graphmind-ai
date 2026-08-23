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
    chunks = chunker.chunk_document("eval_doc.txt", "txt", extracted_data, doc_id="doc_eval_01")
    
    embedded_chunks = embedding_service.embed_chunks(chunks)
    qdrant_service.upsert_chunks(embedded_chunks)
    print(f"Indexed {len(embedded_chunks)} chunks from eval_doc.txt.")

def index_multi_doc_data(embedding_service: LocalEmbeddingService, qdrant_service: QdrantService):
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
    
    # Doc 1
    with open("backend/tests/data/eval_doc.txt", "r", encoding="utf-8") as f:
        text1 = f.read()
    chunks1 = chunker.chunk_document("eval_doc.txt", "txt", [{"page_number": 1, "text": text1}], doc_id="doc_eval_01")
    
    # Doc 2
    with open("backend/tests/data/eval_doc_2.txt", "r", encoding="utf-8") as f:
        text2 = f.read()
    chunks2 = chunker.chunk_document("eval_doc_2.txt", "txt", [{"page_number": 1, "text": text2}], doc_id="doc_eval_02")
    
    all_chunks = chunks1 + chunks2
    embedded_chunks = embedding_service.embed_chunks(all_chunks)
    qdrant_service.upsert_chunks(embedded_chunks)
    print(f"Indexed {len(embedded_chunks)} chunks across multiple documents.")

def calculate_metrics(results: List[Dict[str, Any]], expected_source: str, expected_keywords: List[str], k: int) -> bool:
    if not expected_source:
        return True
        
    top_k_results = results[:k]
    
    for res in top_k_results:
        if res.get("source") == expected_source:
            text = res.get("text", "").lower()
            if all(kw.lower() in text for kw in expected_keywords):
                return True
    return False

def run_retrieval_benchmark(dataset_file: str, qdrant_service: QdrantService, embedding_service: LocalEmbeddingService, title: str):
    with open(dataset_file, "r", encoding="utf-8") as f:
        eval_data = json.load(f)
        
    thresholds_to_test = [0.0, 0.2, 0.3, 0.4]
    print(f"\n--- {title} ---")
    
    for threshold in thresholds_to_test:
        print(f"\nEvaluating with Threshold: {threshold}")
        t_hits_at_1, t_hits_at_3, t_hits_at_5 = 0, 0, 0
        t_valid = 0
        
        for item in eval_data:
            question = item["question"]
            expected_source = item["expected_source"]
            expected_keywords = item["expected_keywords"]
            
            if not expected_source:
                continue
                
            t_valid += 1
            
            embedded = embedding_service.embed_chunks([{"text": question}])
            query_vector = embedded[0]["embedding"]
            
            results = qdrant_service.search(query_vector=query_vector, top_k=5)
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

def evaluate():
    embedding_service = LocalEmbeddingService()
    location = os.environ.get("QDRANT_EVAL_LOCATION", ":memory:")
    
    # 1. Single-doc retrieval benchmark
    qdrant_service_single = QdrantService(location=location, collection_name="eval_graphmind_documents")
    index_test_data(embedding_service, qdrant_service_single)
    run_retrieval_benchmark("backend/tests/data/rag_eval.json", qdrant_service_single, embedding_service, "Single-Document Retrieval Evaluation")
    
    # 2. Multi-doc retrieval benchmark
    qdrant_service_multi = QdrantService(location=location, collection_name="eval_multi_graphmind_documents")
    index_multi_doc_data(embedding_service, qdrant_service_multi)
    run_retrieval_benchmark("backend/tests/data/multi_doc_eval.json", qdrant_service_multi, embedding_service, "Multi-Document Retrieval Evaluation")

if __name__ == "__main__":
    evaluate()

