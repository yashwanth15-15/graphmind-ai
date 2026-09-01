import os
import json
from typing import List, Dict, Any

from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService
from backend.app.retrieval.service import RetrievalService
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.fusion import ReciprocalRankFusion
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.retrieval.diversity import DocumentDiversityFilter
from backend.app.retrieval.strategy import RetrievalStrategyExecutor
from backend.app.llm.ollama_service import OllamaService
from backend.app.rag.service import RAGService
from backend.app.rag.context import ContextAssembler
from backend.app.routing.models import RetrievalStrategy
from backend.app.core.config import settings

from backend.tests.evaluate import (
    load_eval_dataset,
    index_canonical_test_documents,
    calculate_document_coverage_at_k,
    check_expected_facts,
)

def diagnose():
    dataset_path = "backend/tests/data/expanded_rag_eval.json"
    dataset = load_eval_dataset(dataset_path)

    embedding_service = LocalEmbeddingService(model_name=settings.EMBEDDING_MODEL)
    qdrant_service = QdrantService(location=":memory:", collection_name="eval_diag_docs")
    index_canonical_test_documents(embedding_service, qdrant_service)
    retrieval_service = RetrievalService(qdrant_service=qdrant_service)
    llm_service = OllamaService(model_name=settings.LLM_MODEL)

    bm25 = BM25Retriever(retrieval_service=retrieval_service, k1=settings.BM25_K1, b=settings.BM25_B)
    rrf = ReciprocalRankFusion(k=settings.RRF_K)
    reranker = CrossEncoderReranker(model_name=settings.RERANKER_MODEL)
    diversity = DocumentDiversityFilter(max_per_doc=settings.DIVERSITY_MAX_CHUNKS_PER_DOC)

    # 1. Inspect Multi-Doc Coverage Difference between Hybrid vs Hybrid+Reranker
    exec_hybrid = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=settings.SCORE_THRESHOLD,
        bm25_retriever=bm25,
        rrf=rrf,
        reranker=None,
        diversity_filter=diversity,
    )

    exec_rerank = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=settings.SCORE_THRESHOLD,
        bm25_retriever=bm25,
        rrf=rrf,
        reranker=reranker,
        diversity_filter=diversity,
    )

    print("\n=======================================================")
    print("1. MULTI-DOCUMENT COVERAGE REGRESSION INVESTIGATION")
    print("=======================================================")
    for item in dataset:
        exp_docs = item["expected_documents"]
        cat = item["category"]
        if len(exp_docs) >= 3 or cat in ("aggregation", "document_aware"):
            q = item["question"]
            res_h = exec_hybrid.execute(RetrievalStrategy.VECTOR_SEARCH, q, top_k=5)
            cov_h = calculate_document_coverage_at_k(res_h, exp_docs, 5)

            res_r = exec_rerank.execute(RetrievalStrategy.VECTOR_SEARCH, q, top_k=5)
            cov_r = calculate_document_coverage_at_k(res_r, exp_docs, 5)

            if cov_r < cov_h:
                print(f"\n[COVERAGE DROP] Q: {q}")
                print(f"  Expected Docs ({len(exp_docs)}): {exp_docs}")
                print(f"  Hybrid Coverage: {cov_h*100:.1f}% -> Selected: {[c.get('source') for c in res_h]}")
                print(f"  Rerank Coverage: {cov_r*100:.1f}% -> Selected: {[c.get('source') for c in res_r]}")

                # Detailed Candidate Inspection
                # Dense
                embedded = embedding_service.embed_chunks([{"text": q}])[0]["embedding"]
                dense_raw = retrieval_service.search(query_vector=embedded, top_k=20)
                dense_sources = [c.get("source") for c in dense_raw]
                # BM25
                bm25_raw = bm25.search(query=q, top_k=20, retrieval_service=retrieval_service)
                bm25_sources = [c.get("source") for c in bm25_raw]
                # RRF
                rrf_cand = rrf.fuse([dense_raw, bm25_raw], k=settings.RRF_K)
                rrf_sources = [c.get("source") for c in rrf_cand]
                # Reranked
                rerank_cand = reranker.rerank(q, rrf_cand[:20])
                rerank_sources = [c.get("source") for c in rerank_cand]

                print(f"  Dense Top-10:   {dense_sources[:10]}")
                print(f"  BM25 Top-10:    {bm25_sources[:10]}")
                print(f"  RRF Top-10:     {rrf_sources[:10]}")
                print(f"  Rerank Top-10:  {rerank_sources[:10]}")

    # 2. Inspect Groundedness Difference between No-Compression vs Compression
    print("\n=======================================================")
    print("2. CONTEXT COMPRESSION GROUNDEDNESS DROP INVESTIGATION")
    print("=======================================================")
    rag_no_comp = RAGService(embedding_service=embedding_service, retrieval_service=retrieval_service, llm_service=llm_service)
    rag_no_comp.strategy_executor = exec_rerank
    rag_no_comp.context_assembler = ContextAssembler(max_context_chars=settings.MAX_CONTEXT_CHARS, compression_enabled=False)

    rag_comp = RAGService(embedding_service=embedding_service, retrieval_service=retrieval_service, llm_service=llm_service)
    rag_comp.strategy_executor = exec_rerank
    rag_comp.context_assembler = ContextAssembler(max_context_chars=settings.MAX_CONTEXT_CHARS, compression_enabled=True, compression_max_chunk_chars=settings.COMPRESSION_MAX_CHUNK_CHARS)

    sample_eval = [item for item in dataset if item["category"] in ("basic_factual", "comparison", "contradiction", "unanswerable")]
    for item in sample_eval:
        q = item["question"]
        exp_facts = item["expected_keywords"]
        if not exp_facts:
            continue

        ans_no_comp, src_no_comp = rag_no_comp.query(q, top_k=5)
        fact_no_comp = check_expected_facts(ans_no_comp, exp_facts)

        ans_comp, src_comp = rag_comp.query(q, top_k=5)
        fact_comp = check_expected_facts(ans_comp, exp_facts)

        if fact_no_comp and not fact_comp:
            print(f"\n[GROUNDEDNESS DROP] Q: {q}")
            print(f"  Expected Facts: {exp_facts}")
            print(f"  Answer WITHOUT Compression (PASS): {ans_no_comp}")
            print(f"  Answer WITH Compression (FAIL):    {ans_comp}")
            
            # Show chunks
            chunks = exec_rerank.execute(RetrievalStrategy.VECTOR_SEARCH, q, top_k=5)
            c_str_no_comp, _ = rag_no_comp.context_assembler.assemble(chunks)
            c_str_comp, _ = rag_comp.context_assembler.assemble(chunks)
            print(f"  Context Uncompressed Length: {len(c_str_no_comp)}")
            print(f"  Context Compressed Length:   {len(c_str_comp)}")

if __name__ == "__main__":
    diagnose()
