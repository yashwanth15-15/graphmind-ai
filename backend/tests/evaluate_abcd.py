"""
A/B/C/D Evaluation Benchmark for GraphMind.
Compares:
  A. HYBRID (Dense + BM25Plus + RRF + Document Diversity)
  B. HYBRID + RERANKER
  C. HYBRID + RERANKER + COMPRESSION
  D. HYBRID + RERANKER + IMPROVED DOCUMENT-AWARE SELECTION (Compression OFF)
"""

import json
import time
import os
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional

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
from backend.app.routing.intent import IntentClassifier
from backend.app.routing.models import RetrievalStrategy
from backend.app.core.config import settings

from backend.tests.evaluate import (
    load_eval_dataset,
    index_canonical_test_documents,
    calculate_recall_at_k,
    calculate_precision_at_k,
    calculate_document_coverage_at_k,
    calculate_mrr,
    check_expected_facts,
    check_citation_correctness,
    check_citation_completeness,
)


class ImprovedDocumentDiversityFilter:
    """
    Improved Document-Aware Selection for Reranked candidates.
    Pass 1: Takes 1 best chunk per unique document (sorted by cross-encoder score).
    Pass 2+: Fills remaining slots with highest scoring remaining chunks up to max_per_doc.
    """
    def __init__(self, max_per_doc: int = 2) -> None:
        self.max_per_doc = max_per_doc

    def filter(self, chunks: List[Dict[str, Any]], top_k: int = 5, max_per_doc: int | None = None) -> List[Dict[str, Any]]:
        if not chunks:
            return []

        doc_ids = {c.get("doc_id", "") for c in chunks}
        if len(doc_ids) <= 1:
            return chunks[:top_k]

        cap = max_per_doc if max_per_doc is not None else self.max_per_doc

        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        group_order: List[str] = []

        for chunk in chunks:
            did = chunk.get("doc_id", "__unknown__")
            if did not in groups:
                group_order.append(did)
            groups[did].append(chunk)

        for did in group_order:
            groups[did].sort(key=lambda c: c.get("score", 0.0), reverse=True)

        group_order.sort(
            key=lambda did: groups[did][0].get("score", 0.0) if groups[did] else 0.0,
            reverse=True,
        )

        selected: List[Dict[str, Any]] = []
        taken: Dict[str, int] = defaultdict(int)

        # Pass 1: Take at most 1 chunk per unique document
        for did in group_order:
            if len(selected) >= top_k:
                break
            group = groups[did]
            if len(group) > 0 and taken[did] < cap:
                selected.append(group[0])
                taken[did] += 1

        # Pass 2: Fill remaining slots with next highest-scoring chunks
        if len(selected) < top_k:
            remaining = []
            for did in group_order:
                group = groups[did]
                for idx in range(taken[did], min(len(group), cap)):
                    remaining.append(group[idx])
            
            remaining.sort(key=lambda c: c.get("score", 0.0), reverse=True)
            for c in remaining:
                if len(selected) >= top_k:
                    break
                selected.append(c)

        return selected


def evaluate_configuration(
    name: str,
    executor: RetrievalStrategyExecutor,
    assembler: ContextAssembler,
    dataset: List[Dict[str, Any]],
    llm_service: OllamaService,
    embedding_service: LocalEmbeddingService,
    retrieval_service: RetrievalService,
) -> Dict[str, Any]:
    print(f"\n=======================================================")
    print(f"EVALUATING CONFIGURATION: {name}")
    print(f"=======================================================")

    rag_service = RAGService(
        embedding_service=embedding_service,
        retrieval_service=retrieval_service,
        llm_service=llm_service,
    )
    rag_service.strategy_executor = executor
    rag_service.context_assembler = assembler

    single_rec1, single_rec3, single_rec5 = [], [], []
    single_prec1, single_prec3, single_prec5 = [], [], []
    single_mrr_list = []
    pairwise_rec5 = []
    multidoc_cov5 = []

    citation_corr_list = []
    citation_comp_list = []
    fact_match_list = []

    retrieval_latencies = []
    total_latencies = []

    intent_classifier = IntentClassifier()

    for item in dataset:
        q = item["question"]
        exp_docs = item["expected_documents"]
        exp_facts = item["expected_keywords"]
        cat = item["category"]

        parsed_intent = intent_classifier.classify(q)

        t0 = time.perf_counter()
        retrieved = executor.execute(
            strategy=RetrievalStrategy.VECTOR_SEARCH,
            query=q,
            top_k=5,
            retrieval_service=retrieval_service,
            embedding_service=embedding_service,
            intent=parsed_intent.intent,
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
        "name": name,
        "recall_1": round(avg(single_rec1), 1),
        "recall_3": round(avg(single_rec3), 1),
        "recall_5": round(avg(single_rec5), 1),
        "pairwise_recall_5": round(avg(pairwise_rec5), 1),
        "multi_doc_coverage_5": round(avg(multidoc_cov5), 1),
        "mrr": round(avg_raw(single_mrr_list), 3),
        "precision_5": round(avg(single_prec5), 1),
        "groundedness": round(avg(fact_match_list), 1),
        "citation_correctness": round(avg(citation_corr_list), 1),
        "citation_completeness": round(avg(citation_comp_list), 1),
        "avg_retrieval_latency_ms": round(avg_raw(retrieval_latencies), 1),
        "avg_total_latency_ms": round(avg_raw(total_latencies), 1),
    }

    print(f"Results for {name}:")
    for k, v in summary.items():
        if k != "name":
            if "latency" in k:
                print(f"  {k}: {v} ms")
            elif "mrr" in k:
                print(f"  {k}: {v}")
            else:
                print(f"  {k}: {v}%")

    return summary


def run_all():
    dataset_path = "backend/tests/data/expanded_rag_eval.json"
    dataset = load_eval_dataset(dataset_path)

    embedding_service = LocalEmbeddingService(model_name=settings.EMBEDDING_MODEL)
    location = os.environ.get("QDRANT_EVAL_LOCATION", ":memory:")
    qdrant_service = QdrantService(location=location, collection_name="eval_abcd_docs")
    index_canonical_test_documents(embedding_service, qdrant_service)
    retrieval_service = RetrievalService(qdrant_service=qdrant_service)
    llm_service = OllamaService(model_name=settings.LLM_MODEL)

    bm25 = BM25Retriever(retrieval_service=retrieval_service, k1=settings.BM25_K1, b=settings.BM25_B)
    rrf = ReciprocalRankFusion(k=settings.RRF_K)
    reranker = CrossEncoderReranker(model_name=settings.RERANKER_MODEL)
    orig_diversity = DocumentDiversityFilter(max_per_doc=2)
    improved_diversity = ImprovedDocumentDiversityFilter(max_per_doc=2)

    # Config A: Hybrid Baseline
    exec_a = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=settings.SCORE_THRESHOLD,
        bm25_retriever=bm25,
        rrf=rrf,
        reranker=None,
        diversity_filter=orig_diversity,
    )
    asm_a = ContextAssembler(max_context_chars=settings.MAX_CONTEXT_CHARS, compression_enabled=False)

    # Config B: Hybrid + Reranker
    exec_b = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=settings.SCORE_THRESHOLD,
        bm25_retriever=bm25,
        rrf=rrf,
        reranker=reranker,
        diversity_filter=orig_diversity,
    )
    asm_b = ContextAssembler(max_context_chars=settings.MAX_CONTEXT_CHARS, compression_enabled=False)

    # Config C: Hybrid + Reranker + Compression
    exec_c = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=settings.SCORE_THRESHOLD,
        bm25_retriever=bm25,
        rrf=rrf,
        reranker=reranker,
        diversity_filter=orig_diversity,
    )
    asm_c = ContextAssembler(max_context_chars=settings.MAX_CONTEXT_CHARS, compression_enabled=True, compression_max_chunk_chars=settings.COMPRESSION_MAX_CHUNK_CHARS)

    # Config D: Hybrid + Reranker + Improved Document-Aware Selection (Compression OFF)
    exec_d = RetrievalStrategyExecutor(
        retrieval_service=retrieval_service,
        embedding_service=embedding_service,
        score_threshold=settings.SCORE_THRESHOLD,
        bm25_retriever=bm25,
        rrf=rrf,
        reranker=reranker,
        diversity_filter=improved_diversity,
    )
    asm_d = ContextAssembler(max_context_chars=settings.MAX_CONTEXT_CHARS, compression_enabled=False)

    res_a = evaluate_configuration("A. Hybrid Baseline", exec_a, asm_a, dataset, llm_service, embedding_service, retrieval_service)
    res_b = evaluate_configuration("B. Hybrid + Reranker", exec_b, asm_b, dataset, llm_service, embedding_service, retrieval_service)
    res_c = evaluate_configuration("C. Hybrid + Reranker + Compression", exec_c, asm_c, dataset, llm_service, embedding_service, retrieval_service)
    res_d = evaluate_configuration("D. Hybrid + Reranker + Improved Doc-Aware (Comp OFF)", exec_d, asm_d, dataset, llm_service, embedding_service, retrieval_service)

    all_res = [res_a, res_b, res_c, res_d]
    with open("backend/tests/data/ablation_abcd_results.json", "w") as f:
        json.dump(all_res, f, indent=2)

    print("\n=========================================================================================")
    print("A/B/C/D COMPARISON SUMMARY TABLE")
    print("=========================================================================================")
    metrics = [
        ("Recall@1", "recall_1", "%"),
        ("Recall@3", "recall_3", "%"),
        ("Recall@5", "recall_5", "%"),
        ("Pairwise Recall@5", "pairwise_recall_5", "%"),
        ("Multi-Doc Coverage@5", "multi_doc_coverage_5", "%"),
        ("MRR", "mrr", ""),
        ("Precision@5", "precision_5", "%"),
        ("Groundedness", "groundedness", "%"),
        ("Citation Correctness", "citation_correctness", "%"),
        ("Citation Completeness", "citation_completeness", "%"),
        ("Avg Retrieval Latency", "avg_retrieval_latency_ms", " ms"),
        ("Avg Total Latency", "avg_total_latency_ms", " ms"),
    ]

    header = f"{'Metric':<25} | {'A. Hybrid':<12} | {'B. +Reranker':<12} | {'C. +Compression':<15} | {'D. +Doc-Aware':<15}"
    print(header)
    print("-" * len(header))

    for label, key, suffix in metrics:
        row = f"{label:<25} | "
        for r in all_res:
            val = r[key]
            if suffix == "%":
                row += f"{val:5.1f}%{'':<6} | "
            elif suffix == " ms":
                row += f"{val:5.1f} ms{'':<4} | "
            else:
                row += f"{val:5.3f}{'':<7} | "
        print(row)
    print("=========================================================================================\n")


if __name__ == "__main__":
    run_all()
