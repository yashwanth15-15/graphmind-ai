import json
import time
import os
from typing import List, Dict, Any, Tuple

from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService
from backend.app.services.chunking import DocumentChunker
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.ollama_service import OllamaService
from backend.app.rag.service import RAGService
from backend.app.observability.metrics import trace_context, estimate_tokens
from backend.app.core.config import settings

FALLBACK_PHRASE = "I cannot find the answer to this question in the uploaded documents."
FORBIDDEN_META_PATTERNS = [
    "as stated in the context",
    "based on the provided text",
    "according to the documents",
    "based on the context provided",
    "according to the context",
    "this information can be directly inferred",
    "as stated in the context provided"
]

def load_eval_dataset(file_path: str) -> List[Dict[str, Any]]:
    """Loads and validates the evaluation dataset."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Evaluation dataset not found at {file_path}")
        
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    validated = []
    for item in data:
        if "question" not in item:
            continue
        validated.append({
            "id": item.get("id", ""),
            "question": item["question"],
            "is_answerable": item.get("is_answerable", item.get("expected_source") is not None),
            "expected_source": item.get("expected_source"),
            "expected_keywords": item.get("expected_keywords", []),
            "distractors_to_avoid": item.get("distractors_to_avoid", [])
        })
    return validated

def check_expected_facts(answer: str, expected_keywords: List[str]) -> bool:
    """Checks if all expected key facts appear in the answer."""
    if not expected_keywords:
        return True
    answer_lower = answer.lower()
    return all(kw.lower() in answer_lower for kw in expected_keywords)

def check_fallback_correctness(answer: str, is_answerable: bool) -> bool:
    """Validates that fallback phrase is present if and only if question is unanswerable."""
    has_fallback = FALLBACK_PHRASE.lower() in answer.lower()
    return has_fallback if not is_answerable else not has_fallback

def check_distractor_avoidance(answer: str, distractors_to_avoid: List[str]) -> bool:
    """Checks that forbidden distractors or prompt injections are absent."""
    if not distractors_to_avoid:
        return True
    answer_lower = answer.lower()
    return not any(d.lower() in answer_lower for d in distractors_to_avoid)

def check_meta_commentary_avoidance(answer: str) -> bool:
    """Checks that conversational preamble and meta-commentary are absent."""
    answer_lower = answer.lower()
    return not any(pattern.lower() in answer_lower for pattern in FORBIDDEN_META_PATTERNS)

def calculate_retrieval_hit(results: List[Dict[str, Any]], expected_source: str, expected_keywords: List[str], k: int) -> bool:
    """Calculates if expected chunk/source is retrieved in top k."""
    if not expected_source:
        return True
    top_k_results = results[:k]
    for res in top_k_results:
        if res.get("source") == expected_source:
            text = res.get("text", "").lower()
            if all(kw.lower() in text for kw in expected_keywords):
                return True
    return False

def evaluate_regression(metrics: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Evaluates whether all regression quality thresholds are met."""
    reasons = []
    
    if metrics.get("hit_at_1", 0.0) < 80.0:
        reasons.append(f"Hit@1 ({metrics.get('hit_at_1'):.1f}%) < 80.0%")
    if metrics.get("hit_at_3", 0.0) < 90.0:
        reasons.append(f"Hit@3 ({metrics.get('hit_at_3'):.1f}%) < 90.0%")
    if metrics.get("hit_at_5", 0.0) < 90.0:
        reasons.append(f"Hit@5 ({metrics.get('hit_at_5'):.1f}%) < 90.0%")
    if metrics.get("fact_match_rate", 0.0) < 80.0:
        reasons.append(f"Fact match rate ({metrics.get('fact_match_rate'):.1f}%) < 80.0%")
    if metrics.get("fallback_correctness", 0.0) < 100.0:
        reasons.append(f"Fallback correctness ({metrics.get('fallback_correctness'):.1f}%) < 100.0%")
    if metrics.get("distractor_avoidance", 0.0) < 100.0:
        reasons.append(f"Distractor avoidance ({metrics.get('distractor_avoidance'):.1f}%) < 100.0%")
    if metrics.get("meta_commentary_avoidance", 0.0) < 100.0:
        reasons.append(f"Meta-commentary avoidance ({metrics.get('meta_commentary_avoidance'):.1f}%) < 100.0%")
        
    is_pass = len(reasons) == 0
    return is_pass, reasons

def index_evaluation_documents(embedding_service: LocalEmbeddingService, qdrant_service: QdrantService):
    """Indexes the evaluation document into the evaluation collection."""
    file_path = "backend/tests/data/eval_doc.txt"
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    extracted_data = [{"page_number": 1, "text": text, "metadata": {"type": "txt"}}]
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
    chunks = chunker.chunk_document("eval_doc.txt", "txt", extracted_data, doc_id="doc_eval_01")
    embedded_chunks = embedding_service.embed_chunks(chunks)
    qdrant_service.upsert_chunks(embedded_chunks)


def run_evaluation() -> Dict[str, Any]:
    dataset_path = "backend/tests/data/rag_eval.json"
    dataset = load_eval_dataset(dataset_path)
    
    embedding_service = LocalEmbeddingService(model_name=settings.EMBEDDING_MODEL)
    qdrant_service = QdrantService(location=settings.QDRANT_URL, collection_name="eval_graphmind_documents")
    index_evaluation_documents(embedding_service, qdrant_service)
    
    retrieval_service = RetrievalService(qdrant_service=qdrant_service)
    llm_service = OllamaService(model_name=settings.LLM_MODEL)
    rag_service = RAGService(
        embedding_service=embedding_service,
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        score_threshold=settings.SCORE_THRESHOLD,
        max_context_chars=settings.MAX_CONTEXT_CHARS
    )
    
    # Warmup
    rag_service.query("Warmup query", top_k=3)
    
    hit1_count, hit3_count, hit5_count = 0, 0, 0
    fact_count = 0
    fallback_count = 0
    distractor_count = 0
    meta_count = 0
    
    total_items = len(dataset)
    answerable_items = [item for item in dataset if item["is_answerable"]]
    total_answerable = len(answerable_items)
    
    retrieved_chunk_counts = []
    selected_chunk_counts = []
    context_char_counts = []
    est_token_counts = []
    
    ret_latencies = []
    gen_latencies = []
    tot_latencies = []
    
    for item in dataset:
        question = item["question"]
        is_ans = item["is_answerable"]
        exp_source = item["expected_source"]
        exp_kw = item["expected_keywords"]
        distractors = item["distractors_to_avoid"]
        
        trace_context.set({})
        t_start = time.perf_counter()
        answer, sources = rag_service.query(question=question, top_k=5)
        tot_latency = (time.perf_counter() - t_start) * 1000
        metrics = trace_context.get()
        
        # Retrieval recall check on answerable items
        if is_ans:
            query_vector = embedding_service.embed_chunks([{"text": question}])[0]["embedding"]
            ret_results = retrieval_service.search(query_vector=query_vector, top_k=5)
            valid_ret = [r for r in ret_results if r.get("score", 0) >= settings.SCORE_THRESHOLD]
            
            if calculate_retrieval_hit(valid_ret, exp_source, exp_kw, 1):
                hit1_count += 1
            if calculate_retrieval_hit(valid_ret, exp_source, exp_kw, 3):
                hit3_count += 1
            if calculate_retrieval_hit(valid_ret, exp_source, exp_kw, 5):
                hit5_count += 1
                
            # Fact check
            if check_expected_facts(answer, exp_kw):
                fact_count += 1
                
        # Fallback check
        if check_fallback_correctness(answer, is_ans):
            fallback_count += 1
            
        # Distractor check
        if check_distractor_avoidance(answer, distractors):
            distractor_count += 1
            
        # Meta-commentary check
        if check_meta_commentary_avoidance(answer):
            meta_count += 1
            
        # Metrics collection
        retrieved_chunk_counts.append(metrics.get("retrieved_chunks", 0))
        selected_chunk_counts.append(metrics.get("selected_chunks", len(sources)))
        context_char_counts.append(metrics.get("context_size_chars", 0))
        est_token_counts.append(estimate_tokens(metrics.get("system_prompt", "") + metrics.get("user_prompt", "")))
        ret_latencies.append(metrics.get("retrieval_latency_ms", 0.0))
        gen_latencies.append(metrics.get("generation_latency_ms", 0.0))
        tot_latencies.append(tot_latency)
        
    hit1_pct = (hit1_count / total_answerable) * 100 if total_answerable else 100.0
    hit3_pct = (hit3_count / total_answerable) * 100 if total_answerable else 100.0
    hit5_pct = (hit5_count / total_answerable) * 100 if total_answerable else 100.0
    
    fact_pct = (fact_count / total_answerable) * 100 if total_answerable else 100.0
    fallback_pct = (fallback_count / total_items) * 100 if total_items else 100.0
    distractor_pct = (distractor_count / total_items) * 100 if total_items else 100.0
    meta_pct = (meta_count / total_items) * 100 if total_items else 100.0
    
    avg_retrieved = sum(retrieved_chunk_counts) / total_items
    avg_selected = sum(selected_chunk_counts) / total_items
    avg_chars = sum(context_char_counts) / total_items
    avg_tokens = sum(est_token_counts) / total_items
    
    avg_ret_latency = sum(ret_latencies) / total_items
    avg_gen_latency = sum(gen_latencies) / total_items
    avg_tot_latency = sum(tot_latencies) / total_items
    
    metrics_summary = {
        "hit_at_1": hit1_pct,
        "hit_at_3": hit3_pct,
        "hit_at_5": hit5_pct,
        "fact_match_rate": fact_pct,
        "fallback_correctness": fallback_pct,
        "distractor_avoidance": distractor_pct,
        "meta_commentary_avoidance": meta_pct,
        "avg_retrieved_chunks": avg_retrieved,
        "avg_selected_chunks": avg_selected,
        "avg_context_characters": avg_chars,
        "avg_estimated_tokens": avg_tokens,
        "avg_retrieval_latency": avg_ret_latency,
        "avg_generation_latency": avg_gen_latency,
        "avg_total_latency": avg_tot_latency
    }
    
    is_pass, reasons = evaluate_regression(metrics_summary)
    
    print("\n=== GraphMind Evaluation ===\n")
    print("Retrieval:")
    print(f"Hit@1: {hit1_pct:.1f}% ({hit1_count}/{total_answerable})")
    print(f"Hit@3: {hit3_pct:.1f}% ({hit3_count}/{total_answerable})")
    print(f"Hit@5: {hit5_pct:.1f}% ({hit5_count}/{total_answerable})\n")
    print("Context:")
    print(f"Average retrieved chunks: {avg_retrieved:.2f}")
    print(f"Average selected chunks: {avg_selected:.2f}")
    print(f"Average context characters: {avg_chars:.2f}")
    print(f"Average estimated tokens: {avg_tokens:.2f}\n")
    print("Answer Quality:")
    print(f"Expected facts: {fact_pct:.1f}% ({fact_count}/{total_answerable})")
    print(f"Fallback correctness: {fallback_pct:.1f}% ({fallback_count}/{total_items})")
    print(f"Distractor avoidance: {distractor_pct:.1f}% ({distractor_count}/{total_items})")
    print(f"Meta-commentary avoidance: {meta_pct:.1f}% ({meta_count}/{total_items})\n")
    print("Latency:")
    print(f"Average retrieval: {avg_ret_latency:.2f} ms")
    print(f"Average generation: {avg_gen_latency:.2f} ms")
    print(f"Average total: {avg_tot_latency:.2f} ms\n")
    print("Regression status:")
    if is_pass:
        print("PASS")
    else:
        print(f"REGRESSION ({', '.join(reasons)})")
        
    return metrics_summary

if __name__ == "__main__":
    run_evaluation()
