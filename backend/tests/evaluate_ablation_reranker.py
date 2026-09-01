"""
Ablation and A/B Evaluation Framework for GraphMind Reranker & Context Compression.
Compares:
  1. HYBRID (Dense + BM25Plus + RRF + Document Diversity)
  2. HYBRID_RERANKER (Hybrid + Cross-Encoder Reranker)
  3. HYBRID_RERANKER_COMPRESSION (Hybrid + Cross-Encoder Reranker + Evidence-Aware Compression)

Measures:
  - Single Recall@1/3/5, MRR, Precision@5
  - Pairwise Recall@5
  - Multi-Document Coverage@5
  - Citation Correctness & Completeness
  - Groundedness / Fact Match
  - Latency Breakdowns (Retrieval, Reranker, Generation, Total)
"""

import json
import time
import os
from typing import List, Dict, Any, Tuple, Optional

from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService
from backend.app.services.chunking import DocumentChunker
from backend.app.retrieval.service import RetrievalService
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.fusion import ReciprocalRankFusion
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.retrieval.diversity import DocumentDiversityFilter
from backend.app.retrieval.strategy import RetrievalStrategyExecutor
from backend.app.llm.ollama_service import OllamaService
from backend.app.rag.service import RAGService
from backend.app.rag.context import ContextAssembler
from backend.app.routing.router import QueryRouter
from backend.app.routing.models import QueryIntent, RetrievalStrategy
from backend.app.observability.metrics import trace_context
from backend.app.core.config import settings

from backend.tests.evaluate import (
    load_eval_dataset,
    index_canonical_test_documents,
    calculate_recall_at_k,
    calculate_precision_at_k,
    calculate_document_coverage_at_k,
    calculate_mrr,
    check_expected_facts,
    classify_refusal_behavior,
    check_distractor_avoidance,
    check_meta_commentary_avoidance,
    check_citation_correctness,
    check_citation_completeness,
)


def run_reranker_ablation_study(dataset_path: str = "backend/tests/data/expanded_rag_eval.json") -> Dict[str, Any]:
    dataset = load_eval_dataset(dataset_path)

    embedding_service = LocalEmbeddingService(model_name=settings.EMBEDDING_MODEL)
    location = os.environ.get("QDRANT_EVAL_LOCATION", ":memory:")
    qdrant_service = QdrantService(location=location, collection_name="eval_rerank_ablation_docs")
    index_canonical_test_documents(embedding_service, qdrant_service)
    retrieval_service = RetrievalService(qdrant_service=qdrant_service)
    llm_service = OllamaService(model_name=settings.LLM_MODEL)
    router = QueryRouter()

    # Pre-build components
    bm25_retriever = BM25Retriever(
        retrieval_service=retrieval_service,
        k1=settings.BM25_K1,
        b=settings.BM25_B,
    )
    rrf = ReciprocalRankFusion(k=settings.RRF_K)
    reranker = CrossEncoderReranker(model_name=settings.RERANKER_MODEL)
    diversity = DocumentDiversityFilter(max_per_doc=settings.DIVERSITY_MAX_CHUNKS_PER_DOC)

    modes = ["HYBRID", "HYBRID_RERANKER", "HYBRID_RERANKER_COMPRESSION"]
    results_by_mode: Dict[str, Any] = {}

    for mode in modes:
        print(f"\n==================================================")
        print(f"RUNNING EVALUATION FOR CONFIGURATION: {mode}")
        print(f"==================================================")

        if mode == "HYBRID":
            executor = RetrievalStrategyExecutor(
                retrieval_service=retrieval_service,
                embedding_service=embedding_service,
                score_threshold=settings.SCORE_THRESHOLD,
                bm25_retriever=bm25_retriever,
                rrf=rrf,
                reranker=None,
                diversity_filter=diversity,
                bm25_candidate_k=20,
                rrf_k=settings.RRF_K,
                diversity_max_per_doc=settings.DIVERSITY_MAX_CHUNKS_PER_DOC,
                diversity_candidate_multiplier=settings.DIVERSITY_CANDIDATE_MULTIPLIER,
            )
            assembler = ContextAssembler(
                max_context_chars=settings.MAX_CONTEXT_CHARS,
                compression_enabled=False
            )
        elif mode == "HYBRID_RERANKER":
            executor = RetrievalStrategyExecutor(
                retrieval_service=retrieval_service,
                embedding_service=embedding_service,
                score_threshold=settings.SCORE_THRESHOLD,
                bm25_retriever=bm25_retriever,
                rrf=rrf,
                reranker=reranker,
                diversity_filter=diversity,
                bm25_candidate_k=20,
                rrf_k=settings.RRF_K,
                reranker_top_n=settings.RERANKER_CANDIDATE_N,
                diversity_max_per_doc=settings.DIVERSITY_MAX_CHUNKS_PER_DOC,
                diversity_candidate_multiplier=settings.DIVERSITY_CANDIDATE_MULTIPLIER,
            )
            assembler = ContextAssembler(
                max_context_chars=settings.MAX_CONTEXT_CHARS,
                compression_enabled=False
            )
        else:  # HYBRID_RERANKER_COMPRESSION
            executor = RetrievalStrategyExecutor(
                retrieval_service=retrieval_service,
                embedding_service=embedding_service,
                score_threshold=settings.SCORE_THRESHOLD,
                bm25_retriever=bm25_retriever,
                rrf=rrf,
                reranker=reranker,
                diversity_filter=diversity,
                bm25_candidate_k=20,
                rrf_k=settings.RRF_K,
                reranker_top_n=settings.RERANKER_CANDIDATE_N,
                diversity_max_per_doc=settings.DIVERSITY_MAX_CHUNKS_PER_DOC,
                diversity_candidate_multiplier=settings.DIVERSITY_CANDIDATE_MULTIPLIER,
            )
            assembler = ContextAssembler(
                max_context_chars=settings.MAX_CONTEXT_CHARS,
                compression_enabled=True,
                compression_max_chunk_chars=settings.COMPRESSION_MAX_CHUNK_CHARS
            )

        rag_service = RAGService(
            embedding_service=embedding_service,
            retrieval_service=retrieval_service,
            llm_service=llm_service,
            score_threshold=settings.SCORE_THRESHOLD,
            max_context_chars=settings.MAX_CONTEXT_CHARS,
        )
        # Override executor and assembler for mode testing
        rag_service.strategy_executor = executor
        rag_service.context_assembler = assembler

        # Run benchmark
        single_rec1, single_rec3, single_rec5 = [], [], []
        single_prec1, single_prec3, single_prec5 = [], [], []
        single_mrr_list = []
        pairwise_rec5 = []
        multidoc_cov5 = []
        citation_corr_list, citation_comp_list = [], []
        fact_match_list = []
        retrieval_latencies = []
        total_latencies = []

        for item in dataset:
            q = item["question"]
            exp_docs = item["expected_documents"]
            exp_facts = item["expected_keywords"]
            cat = item["category"]

            t0 = time.perf_counter()
            retrieved = executor.execute(
                strategy=RetrievalStrategy.VECTOR_SEARCH,
                query=q,
                top_k=5,
                retrieval_service=retrieval_service,
                embedding_service=embedding_service,
            )
            t_ret = (time.perf_counter() - t0) * 1000
            retrieval_latencies.append(t_ret)

            if len(exp_docs) == 1:
                single_rec1.append(calculate_recall_at_k(retrieved, exp_docs, 1))
                single_rec3.append(calculate_recall_at_k(retrieved, exp_docs, 3))
                single_rec5.append(calculate_recall_at_k(retrieved, exp_docs, 5))
                single_prec1.append(calculate_precision_at_k(retrieved, exp_docs, 1))
                single_prec3.append(calculate_precision_at_k(retrieved, exp_docs, 3))
                single_prec5.append(calculate_precision_at_k(retrieved, exp_docs, 5))
                single_mrr_list.append(calculate_mrr(retrieved, exp_docs))

            if len(exp_docs) == 2 or cat in ("comparison", "cross_document"):
                pairwise_rec5.append(calculate_recall_at_k(retrieved, exp_docs, 5))

            if len(exp_docs) >= 3 or cat in ("aggregation", "document_aware"):
                multidoc_cov5.append(calculate_document_coverage_at_k(retrieved, exp_docs, 5))

            # Sample subset for generation to keep evaluation fast & accurate
            if cat in ("basic_factual", "comparison", "contradiction", "unanswerable"):
                t_gen_start = time.perf_counter()
                ans, srcs = rag_service.query(q, top_k=5)
                tot_lat = (time.perf_counter() - t_gen_start) * 1000
                total_latencies.append(tot_lat)

                c_corr = check_citation_correctness(srcs, exp_docs, item["is_answerable"], route="DOCUMENT", category=cat)
                c_comp = check_citation_completeness(srcs, exp_docs)
                f_match = check_expected_facts(ans, exp_facts) if exp_facts else True

                citation_corr_list.append(1.0 if c_corr else 0.0)
                citation_comp_list.append(c_comp)
                fact_match_list.append(1.0 if f_match else 0.0)

        def avg(lst): return (sum(lst) / len(lst) * 100) if lst else 0.0
        def avg_raw(lst): return (sum(lst) / len(lst)) if lst else 0.0

        summary = {
            "single_recall_1": round(avg(single_rec1), 1),
            "single_recall_3": round(avg(single_rec3), 1),
            "single_recall_5": round(avg(single_rec5), 1),
            "single_prec_5": round(avg(single_prec5), 1),
            "single_mrr": round(avg_raw(single_mrr_list), 3),
            "pairwise_recall_5": round(avg(pairwise_rec5), 1),
            "multidoc_coverage_5": round(avg(multidoc_cov5), 1),
            "citation_correctness": round(avg(citation_corr_list), 1),
            "citation_completeness": round(avg(citation_comp_list), 1),
            "groundedness": round(avg(fact_match_list), 1),
            "avg_retrieval_latency_ms": round(avg_raw(retrieval_latencies), 1),
            "avg_total_latency_ms": round(avg_raw(total_latencies), 1),
        }
        results_by_mode[mode] = summary
        print(f"Results for {mode}: {summary}")

    print("\n================================================================================")
    print("RERANKER & CONTEXT COMPRESSION ABLATION COMPARISON REPORT")
    print("================================================================================")
    print(f"{'Metric':<30} | {'Hybrid':<12} | {'Hybrid+Rerank':<15} | {'Hybrid+Rerank+Comp':<18}")
    print("-" * 85)
    for k in ["single_recall_1", "single_recall_3", "single_recall_5", "single_mrr", "single_prec_5",
              "pairwise_recall_5", "multidoc_coverage_5", "citation_correctness", "citation_completeness",
              "groundedness", "avg_retrieval_latency_ms", "avg_total_latency_ms"]:
        v_h = results_by_mode["HYBRID"].get(k, 0)
        v_hr = results_by_mode["HYBRID_RERANKER"].get(k, 0)
        v_hrc = results_by_mode["HYBRID_RERANKER_COMPRESSION"].get(k, 0)
        print(f"{k:<30} | {str(v_h):<12} | {str(v_hr):<15} | {str(v_hrc):<18}")
    print("================================================================================")

    with open("backend/tests/data/ablation_reranker_results.json", "w", encoding="utf-8") as f:
        json.dump(results_by_mode, f, indent=2)

    return results_by_mode


if __name__ == "__main__":
    run_reranker_ablation_study()
