"""
Ablation and A/B Evaluation Framework for GraphMind RAG.
Compares:
  1. Dense Retrieval Baseline
  2. BM25 / BM25Plus Lexical Retrieval
  3. Hybrid Retrieval (Dense + BM25Plus + RRF + Document Diversity)

Computes all standard retrieval and generation metrics across the frozen 56-query benchmark.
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
from backend.app.retrieval.diversity import DocumentDiversityFilter
from backend.app.retrieval.strategy import RetrievalStrategyExecutor
from backend.app.llm.ollama_service import OllamaService
from backend.app.rag.service import RAGService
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


def run_ablation_study(dataset_path: str = "backend/tests/data/expanded_rag_eval.json") -> Dict[str, Any]:
    dataset = load_eval_dataset(dataset_path)

    embedding_service = LocalEmbeddingService(model_name=settings.EMBEDDING_MODEL)
    location = os.environ.get("QDRANT_EVAL_LOCATION", ":memory:")
    qdrant_service = QdrantService(location=location, collection_name="eval_ablation_documents")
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
    diversity = DocumentDiversityFilter(max_per_doc=settings.DIVERSITY_MAX_CHUNKS_PER_DOC)

    modes = ["DENSE", "BM25PLUS", "HYBRID_RRF"]
    results_by_mode: Dict[str, Any] = {}

    for mode in modes:
        print(f"\n==================================================")
        print(f"RUNNING EVALUATION FOR MODE: {mode}")
        print(f"==================================================")

        # Configure strategy executor according to mode
        if mode == "DENSE":
            executor = RetrievalStrategyExecutor(
                retrieval_service=retrieval_service,
                embedding_service=embedding_service,
                score_threshold=settings.SCORE_THRESHOLD,
                bm25_retriever=None,
                rrf=None,
                diversity_filter=None,
            )
        elif mode == "BM25PLUS":
            executor = RetrievalStrategyExecutor(
                retrieval_service=retrieval_service,
                embedding_service=embedding_service,
                score_threshold=settings.SCORE_THRESHOLD,
                bm25_retriever=bm25_retriever,
                rrf=None,
                diversity_filter=None,
                bm25_candidate_k=20,
            )
        else:  # HYBRID_RRF
            executor = RetrievalStrategyExecutor(
                retrieval_service=retrieval_service,
                embedding_service=embedding_service,
                score_threshold=settings.SCORE_THRESHOLD,
                bm25_retriever=bm25_retriever,
                rrf=rrf,
                diversity_filter=diversity,
                bm25_candidate_k=settings.BM25_CANDIDATE_K,
                rrf_k=settings.RRF_K,
                diversity_max_per_doc=settings.DIVERSITY_MAX_CHUNKS_PER_DOC,
                diversity_candidate_multiplier=settings.DIVERSITY_CANDIDATE_MULTIPLIER,
            )

        rag_service = RAGService(
            embedding_service=embedding_service,
            retrieval_service=retrieval_service,
            llm_service=llm_service,
            score_threshold=settings.SCORE_THRESHOLD,
            max_context_chars=settings.MAX_CONTEXT_CHARS,
        )
        rag_service.strategy_executor = executor

        # Warmup
        rag_service.query("Warmup query", top_k=3)

        # Metric buckets
        cat_retrieval: Dict[str, Dict[str, List[float]]] = {
            "single_doc": {"recall1": [], "recall3": [], "recall5": [], "prec1": [], "prec3": [], "prec5": [], "mrr": []},
            "pairwise": {"recall1": [], "recall3": [], "recall5": [], "prec1": [], "prec3": [], "prec5": [], "mrr": []},
            "multi_doc": {"cov1": [], "cov3": [], "cov5": [], "prec1": [], "prec3": [], "prec5": [], "mrr": []},
            "multihop": {"recall1": [], "recall3": [], "recall5": [], "prec1": [], "prec3": [], "prec5": [], "mrr": []},
        }

        fact_matches = 0
        refusal_stats: Dict[str, int] = {"CORRECT_REFUSAL": 0, "INCORRECT_ANSWER": 0, "HALLUCINATION": 0, "PASS": 0, "FAIL": 0}
        distractor_clean = 0
        meta_clean = 0
        citation_correct_count = 0
        citation_completeness_list: List[float] = []

        ret_latencies, gen_latencies, tot_latencies = [], [], []

        for idx, item in enumerate(dataset):
            cat = item["category"]
            question = item["question"]
            is_ans = item["is_answerable"]
            exp_route = item["expected_route"]
            exp_docs = item["expected_documents"]
            exp_kw = item["expected_keywords"]
            distractors = item["distractors_to_avoid"]

            decision = router.route_query(question)
            actual_route = decision.route.value

            # 1. Evaluate Retrieval in this mode
            if exp_docs:
                parsed = rag_service.intent_classifier.classify(question)
                strat = parsed.retrieval_strategy
                if strat == RetrievalStrategy.NONE:
                    strat = RetrievalStrategy.VECTOR_SEARCH

                if mode == "BM25PLUS":
                    search_results = bm25_retriever.search(query=question, top_k=5)
                else:
                    search_results = executor.execute(
                        strategy=strat,
                        query=question,
                        top_k=5,
                        intent=parsed.intent,
                    )

                if len(exp_docs) == 1 or cat in ("basic_factual", "paraphrased", "semantic_concept", "document_aware", "negative_retrieval", "single_doc_factual"):
                    bucket = cat_retrieval["single_doc"]
                    bucket["recall1"].append(calculate_recall_at_k(search_results, exp_docs, 1))
                    bucket["recall3"].append(calculate_recall_at_k(search_results, exp_docs, 3))
                    bucket["recall5"].append(calculate_recall_at_k(search_results, exp_docs, 5))
                    bucket["prec1"].append(calculate_precision_at_k(search_results, exp_docs, 1))
                    bucket["prec3"].append(calculate_precision_at_k(search_results, exp_docs, 3))
                    bucket["prec5"].append(calculate_precision_at_k(search_results, exp_docs, 5))
                    bucket["mrr"].append(calculate_mrr(search_results, exp_docs))

                elif cat in ("pairwise", "cross_document", "comparison") and len(exp_docs) == 2:
                    bucket = cat_retrieval["pairwise"]
                    bucket["recall1"].append(calculate_recall_at_k(search_results, exp_docs, 1))
                    bucket["recall3"].append(calculate_recall_at_k(search_results, exp_docs, 3))
                    bucket["recall5"].append(calculate_recall_at_k(search_results, exp_docs, 5))
                    bucket["prec1"].append(calculate_precision_at_k(search_results, exp_docs, 1))
                    bucket["prec3"].append(calculate_precision_at_k(search_results, exp_docs, 3))
                    bucket["prec5"].append(calculate_precision_at_k(search_results, exp_docs, 5))
                    bucket["mrr"].append(calculate_mrr(search_results, exp_docs))

                elif cat == "multi_hop":
                    bucket = cat_retrieval["multihop"]
                    bucket["recall1"].append(calculate_recall_at_k(search_results, exp_docs, 1))
                    bucket["recall3"].append(calculate_recall_at_k(search_results, exp_docs, 3))
                    bucket["recall5"].append(calculate_recall_at_k(search_results, exp_docs, 5))
                    bucket["prec1"].append(calculate_precision_at_k(search_results, exp_docs, 1))
                    bucket["prec3"].append(calculate_precision_at_k(search_results, exp_docs, 3))
                    bucket["prec5"].append(calculate_precision_at_k(search_results, exp_docs, 5))
                    bucket["mrr"].append(calculate_mrr(search_results, exp_docs))

                else:
                    bucket = cat_retrieval["multi_doc"]
                    bucket["cov1"].append(calculate_document_coverage_at_k(search_results, exp_docs, 1))
                    bucket["cov3"].append(calculate_document_coverage_at_k(search_results, exp_docs, 3))
                    bucket["cov5"].append(calculate_document_coverage_at_k(search_results, exp_docs, 5))
                    bucket["prec1"].append(calculate_precision_at_k(search_results, exp_docs, 1))
                    bucket["prec3"].append(calculate_precision_at_k(search_results, exp_docs, 3))
                    bucket["prec5"].append(calculate_precision_at_k(search_results, exp_docs, 5))
                    bucket["mrr"].append(calculate_mrr(search_results, exp_docs))

            # 2. End-to-End Generation & Metrics
            trace_context.set({})
            t_start = time.perf_counter()
            if actual_route == "DIRECT":
                answer = llm_service.generate(
                    system_prompt="You are GraphMind AI. Provide a clear and concise response.",
                    user_prompt=question
                )
                sources = []
                ret_lat = 0.0
                gen_lat = (time.perf_counter() - t_start) * 1000
            else:
                answer, sources = rag_service.query(question=question, top_k=5)
                metrics = trace_context.get()
                ret_lat = metrics.get("retrieval_latency_ms", 0.0)
                gen_lat = metrics.get("generation_latency_ms", 0.0)

            tot_lat = (time.perf_counter() - t_start) * 1000
            ret_latencies.append(ret_lat)
            gen_latencies.append(gen_lat)
            tot_latencies.append(tot_lat)

            # Fact matching
            matched_facts = True
            if is_ans and exp_kw:
                if check_expected_facts(answer, exp_kw):
                    fact_matches += 1
                else:
                    matched_facts = False

            refusal_label = classify_refusal_behavior(answer, is_ans, distractors, actual_route)
            refusal_stats[refusal_label] = refusal_stats.get(refusal_label, 0) + 1

            if check_distractor_avoidance(answer, distractors):
                distractor_clean += 1
            if check_meta_commentary_avoidance(answer):
                meta_clean += 1

            # Citations
            is_single = len(exp_docs) <= 1 or cat in ("basic_factual", "paraphrased", "semantic_concept", "document_aware", "negative_retrieval")
            cit_cat = "single_doc_factual" if is_single else "multi_document"
            if check_citation_correctness(sources, exp_docs, is_ans, actual_route, category=cit_cat):
                citation_correct_count += 1
            if is_ans and exp_docs:
                citation_completeness_list.append(check_citation_completeness(sources, exp_docs))

        # Averages for this mode
        def avg(lst):
            return (sum(lst) / len(lst) * 100) if lst else 0.0

        def avg_raw(lst):
            return (sum(lst) / len(lst)) if lst else 0.0

        single_ret = cat_retrieval["single_doc"]
        pair_ret = cat_retrieval["pairwise"]
        multi_ret = cat_retrieval["multi_doc"]
        multihop_ret = cat_retrieval["multihop"]
        answerable_factual_q = sum(1 for item in dataset if item["is_answerable"] and item["expected_keywords"])

        mode_summary = {
            "single_recall_1": avg(single_ret["recall1"]),
            "single_recall_3": avg(single_ret["recall3"]),
            "single_recall_5": avg(single_ret["recall5"]),
            "single_mrr": avg_raw(single_ret["mrr"]),
            "pairwise_recall_1": avg(pair_ret["recall1"]),
            "pairwise_recall_3": avg(pair_ret["recall3"]),
            "pairwise_recall_5": avg(pair_ret["recall5"]),
            "pairwise_mrr": avg_raw(pair_ret["mrr"]),
            "multihop_recall_1": avg(multihop_ret["recall1"]),
            "multihop_recall_3": avg(multihop_ret["recall3"]),
            "multihop_recall_5": avg(multihop_ret["recall5"]),
            "multidoc_cov_1": avg(multi_ret["cov1"]),
            "multidoc_cov_3": avg(multi_ret["cov3"]),
            "multidoc_cov_5": avg(multi_ret["cov5"]),
            "multidoc_prec_5": avg(multi_ret["prec5"]),
            "multidoc_mrr": avg_raw(multi_ret["mrr"]),
            "fact_match_rate": (fact_matches / answerable_factual_q * 100) if answerable_factual_q else 0.0,
            "citation_correctness": (citation_correct_count / len(dataset) * 100),
            "citation_completeness": avg(citation_completeness_list),
            "distractor_avoidance": (distractor_clean / len(dataset) * 100),
            "meta_commentary_avoidance": (meta_clean / len(dataset) * 100),
            "refusal_stats": refusal_stats,
            "avg_retrieval_latency_ms": avg_raw(ret_latencies),
            "avg_generation_latency_ms": avg_raw(gen_latencies),
            "avg_total_latency_ms": avg_raw(tot_latencies),
        }
        results_by_mode[mode] = mode_summary

        print(f"Results for {mode}:")
        print(f"  Single Recall@1: {mode_summary['single_recall_1']:.1f}% | @3: {mode_summary['single_recall_3']:.1f}% | @5: {mode_summary['single_recall_5']:.1f}%")
        print(f"  Pairwise Recall@5: {mode_summary['pairwise_recall_5']:.1f}%")
        print(f"  Multi-Doc Coverage@1: {mode_summary['multidoc_cov_1']:.1f}% | @3: {mode_summary['multidoc_cov_3']:.1f}% | @5: {mode_summary['multidoc_cov_5']:.1f}%")
        print(f"  Fact Match: {mode_summary['fact_match_rate']:.1f}%")
        print(f"  Citation Correctness: {mode_summary['citation_correctness']:.1f}% | Completeness: {mode_summary['citation_completeness']:.1f}%")
        print(f"  Avg Latency: Total {mode_summary['avg_total_latency_ms']:.1f}ms | Retrieval {mode_summary['avg_retrieval_latency_ms']:.1f}ms | LLM {mode_summary['avg_generation_latency_ms']:.1f}ms")

    with open("backend/tests/data/ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(results_by_mode, f, indent=2)
    print("\nAblation results written to backend/tests/data/ablation_results.json")
    return results_by_mode


if __name__ == "__main__":
    run_ablation_study()
