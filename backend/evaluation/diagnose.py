"""
Phase 4 — Deep Failure Diagnosis Script
Captures full per-item detail for every evaluation case and classifies
each failure into a primary pipeline stage.

Run:  .\.venv\Scripts\python.exe -m backend.evaluation.diagnose
Output: backend/tests/data/phase4_diagnosis.json
"""

import json
import os
import time
import re
import sys
from typing import List, Dict, Any, Optional

from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService
from backend.app.services.chunking import DocumentChunker
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.ollama_service import OllamaService
from backend.app.rag.service import RAGService
from backend.app.routing.router import QueryRouter
from backend.app.routing.models import RouteType
from backend.app.observability.metrics import trace_context
from backend.app.core.config import settings
from backend.tests.evaluate import (
    load_eval_dataset, check_expected_facts, check_distractor_avoidance,
    check_meta_commentary_avoidance, check_citation_correctness,
    check_citation_completeness, classify_refusal_behavior,
    doc_matches, normalize_doc_identifier,
    REFUSAL_REGEX, FALLBACK_PHRASE,
    index_canonical_test_documents,
)

DATASET_PATH = "backend/tests/data/expanded_rag_eval.json"
OUTPUT_PATH  = "backend/tests/data/phase4_diagnosis.json"

# ---------------------------------------------------------------------------
# Stage Classification Rules
# ---------------------------------------------------------------------------
STAGE_LABELS = {
    1: "Query routing",
    2: "Retrieval",
    3: "Reranking",
    4: "Context assembly",
    5: "Context compression",
    6: "LLM generation",
    7: "Citation attribution",
    8: "Evaluation-framework error",
}


def classify_failure_stage(
    item: Dict[str, Any],
    actual_route: str,
    retrieved_chunks: List[Dict],
    final_sources: List[Dict],
    answer: str,
    fact_ok: bool,
    refusal_label: str,
    distractor_ok: bool,
) -> int:
    """
    Assigns a primary failure stage (1-8) following the explicit ordering rule:
    earlier-stage failures take precedence.
    """
    exp_route = item["expected_route"]
    exp_docs  = item["expected_documents"]
    exp_kw    = item["expected_keywords"]
    is_ans    = item["is_answerable"]

    # Stage 1 — routing mismatch
    if actual_route != exp_route:
        return 1

    # Stage 2 — evidence absent from retrieved chunks
    if exp_docs:
        retrieved_sources = [c.get("source") for c in retrieved_chunks if c.get("source")]
        missing = [d for d in exp_docs if not any(doc_matches(r_src, d) for r_src in retrieved_sources)]
        if missing:
            # Check if expected keyword appears in ANY chunk (semantic miss)
            if exp_kw:
                kw_found = any(
                    all(kw.lower() in c.get("text", "").lower() for kw in exp_kw)
                    for c in retrieved_chunks
                )
                if not kw_found:
                    return 2  # Keywords also absent — retrieval failure
            return 2

    # Stage 4 — evidence retrieved but not in final context (assembly cut it)
    if exp_docs and final_sources:
        cited_set = [s.get("source") for s in final_sources if s.get("source")]
        retrieved_set = [c.get("source") for c in retrieved_chunks if c.get("source")]
        # Document was retrieved but dropped from context
        for doc in exp_docs:
            if any(doc_matches(r, doc) for r in retrieved_set) and not any(doc_matches(c, doc) for c in cited_set):
                return 4

    # Stage 8 — evaluation framework error (correct answer but metric says fail)
    # A. is_answerable=False but answer is a valid refusal
    if not is_ans:
        has_refusal = bool(REFUSAL_REGEX.search(answer)) or FALLBACK_PHRASE.lower() in answer.lower()
        if has_refusal and not distractor_ok:
            # refusal is present but distractor check fired — framework issue
            return 8

    # Stage 8 — keyword matching too strict
    if is_ans and exp_kw and not fact_ok:
        answer_lower = answer.lower()
        # Check if the expected keywords are approximately present (synonym/paraphrase)
        approx_present = False
        for kw in exp_kw:
            kw_lower = kw.lower()
            # Partial match or numeric equivalence
            kw_digits = re.sub(r"[^\d]", "", kw_lower)
            if kw_lower in answer_lower or normalize_doc_identifier(kw_lower) in answer_lower:
                approx_present = True
            elif kw_digits and kw_digits in re.sub(r"[^\d]", "", answer_lower):
                approx_present = True  # numeric match
        if not approx_present:
            # Keyword genuinely absent — LLM failure
            pass
        else:
            # Keyword present but exact string didn't match — framework string matching issue
            return 8

    # Stage 7 — citation attribution failure
    if exp_docs and is_ans and actual_route == "DOCUMENT":
        cited_set = [s.get("source") for s in final_sources if s.get("source")]
        if not cited_set or not any(any(doc_matches(c, d) for d in exp_docs) for c in cited_set):
            return 7

    # Stage 6 — LLM generation failure (evidence present, answer wrong)
    return 6


def evidence_present_in_chunks(exp_kw: List[str], chunks: List[Dict]) -> bool:
    if not exp_kw:
        return True
    return any(
        all(kw.lower() in c.get("text", "").lower() for kw in exp_kw)
        for c in chunks
    )


def evidence_present_in_context(exp_kw: List[str], context_str: str) -> bool:
    if not exp_kw:
        return True
    ctx_lower = context_str.lower()
    return all(kw.lower() in ctx_lower for kw in exp_kw)


def main():
    dataset = load_eval_dataset(DATASET_PATH)

    embedding_service = LocalEmbeddingService(model_name=settings.EMBEDDING_MODEL)
    qdrant_service    = QdrantService(location=":memory:", collection_name="eval_diag_v4")
    index_canonical_test_documents(embedding_service, qdrant_service)

    retrieval_service = RetrievalService(qdrant_service=qdrant_service)
    llm_service       = OllamaService(model_name=settings.LLM_MODEL)
    rag_service       = RAGService(
        embedding_service=embedding_service,
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        score_threshold=settings.SCORE_THRESHOLD,
        max_context_chars=settings.MAX_CONTEXT_CHARS,
    )
    router = QueryRouter()

    # Warmup
    rag_service.query("Warmup query", top_k=3)

    records = []
    stage_counts: Dict[int, int] = {}
    category_stage_counts: Dict[str, Dict[int, int]] = {}

    for i, item in enumerate(dataset, 1):
        qid      = item["id"]
        cat      = item["category"]
        question = item["question"]
        is_ans   = item["is_answerable"]
        exp_route= item["expected_route"]
        exp_docs = item["expected_documents"]
        exp_kw   = item["expected_keywords"]
        distractors = item["distractors_to_avoid"]
        notes    = item.get("evaluation_notes", "")

        print(f"[{i:02d}/{len(dataset)}] {qid}: {question[:60]}", file=sys.stderr)

        # Route
        decision     = router.route_query(question)
        actual_route = decision.route.value
        intent       = decision.intent.value if decision.intent else "UNKNOWN"
        route_ok     = (actual_route == exp_route)

        # Raw retrieval (bypassing RAG pipeline)
        query_vec = embedding_service.embed_chunks([{"text": question}])[0]["embedding"]
        raw_results = retrieval_service.search(query_vector=query_vec, top_k=5)
        retrieved_chunks = [r for r in raw_results if r.get("score", 0) >= settings.SCORE_THRESHOLD]

        # Full RAG pipeline
        trace_context.set({})
        t0 = time.perf_counter()
        if actual_route == "DIRECT":
            answer  = llm_service.generate(
                system_prompt="You are GraphMind AI. Provide a clear and concise response.",
                user_prompt=question,
            )
            sources = []
        else:
            answer, sources = rag_service.query(question=question, top_k=5)

        latency_ms = (time.perf_counter() - t0) * 1000
        tc = trace_context.get()

        # Metrics
        fact_ok      = check_expected_facts(answer, exp_kw) if (is_ans and exp_kw) else True
        refusal_lbl  = classify_refusal_behavior(answer, is_ans, distractors, actual_route)
        dist_ok      = check_distractor_avoidance(answer, distractors)
        meta_ok      = check_meta_commentary_avoidance(answer)

        is_single = len(exp_docs) <= 1 or cat in (
            "basic_factual", "paraphrased", "semantic_concept",
            "document_aware", "negative_retrieval", "negative_question", "contradiction"
        )
        cit_cat = "single_doc_factual" if is_single else "multi_document"
        cit_correct  = check_citation_correctness(sources, exp_docs, is_ans, actual_route, cit_cat)
        cit_complete = check_citation_completeness(sources, exp_docs) if (is_ans and exp_docs) else 1.0

        overall_pass = (
            (is_ans and fact_ok and refusal_lbl == "PASS") or
            (not is_ans and refusal_lbl == "CORRECT_REFUSAL")
        )

        # Evidence tracing
        ev_in_chunks  = evidence_present_in_chunks(exp_kw, retrieved_chunks)
        tc = trace_context.get()
        # Context string is embedded inside the user_prompt sent to the LLM
        user_prompt_txt = tc.get("user_prompt", "")
        # Extract the UNTRUSTED_DOCUMENT_DATA block from the prompt
        context_match = re.search(
            r"=== RETRIEVED DOCUMENT EVIDENCE.*?===(.*?)=== END OF DOCUMENT EVIDENCE ===",
            user_prompt_txt, re.DOTALL
        )
        context_str = context_match.group(1).strip() if context_match else user_prompt_txt[:600]
        ev_in_context = evidence_present_in_context(exp_kw, context_str)
        kw_in_answer  = all(kw.lower() in answer.lower() for kw in exp_kw) if exp_kw else True

        # Failure stage
        if overall_pass:
            stage = None
        else:
            stage = classify_failure_stage(
                item, actual_route, retrieved_chunks, sources,
                answer, fact_ok, refusal_lbl, dist_ok
            )
            stage_counts[stage] = stage_counts.get(stage, 0) + 1
            if cat not in category_stage_counts:
                category_stage_counts[cat] = {}
            category_stage_counts[cat][stage] = category_stage_counts[cat].get(stage, 0) + 1

        record = {
            "id": qid,
            "category": cat,
            "query": question,
            "intent": intent,
            "evaluation_notes": notes,
            "is_answerable": is_ans,
            "overall_pass": overall_pass,
            "failure_stage": stage,
            "failure_stage_label": STAGE_LABELS.get(stage, "N/A") if stage else "PASS",
            "routing": {
                "expected": exp_route,
                "actual": actual_route,
                "correct": route_ok,
            },
            "retrieval": {
                "expected_sources": exp_docs,
                "retrieved_sources": [c.get("source") for c in retrieved_chunks],
                "retrieved_chunks": [
                    {
                        "source": c.get("source"),
                        "score": round(c.get("score", 0), 4),
                        "text_preview": c.get("text", "")[:120],
                    }
                    for c in retrieved_chunks
                ],
                "evidence_in_chunks": ev_in_chunks,
            },
            "context": {
                "final_sources_cited": [s.get("source") for s in sources],
                "evidence_in_context": ev_in_context,
                "context_preview": context_str[:300] if context_str else "",
            },
            "answer": {
                "text": answer,
                "expected_facts": exp_kw,
                "fact_match": fact_ok,
                "keyword_in_answer": kw_in_answer,
                "refusal_label": refusal_lbl,
                "distractor_ok": dist_ok,
                "meta_ok": meta_ok,
            },
            "citations": {
                "sources": [s.get("source") for s in sources],
                "correctness": cit_correct,
                "completeness": round(cit_complete, 3),
            },
            "latency_ms": round(latency_ms, 1),
        }
        records.append(record)

    # Summary
    failed = [r for r in records if not r["overall_pass"]]
    total  = len(records)
    n_fail = len(failed)

    stage_summary = [
        {
            "stage": s,
            "label": STAGE_LABELS[s],
            "count": c,
            "pct_of_failures": round(c / n_fail * 100, 1) if n_fail else 0,
        }
        for s, c in sorted(stage_counts.items())
    ]

    output = {
        "summary": {
            "total": total,
            "passed": total - n_fail,
            "failed": n_fail,
            "pass_rate_pct": round((total - n_fail) / total * 100, 1) if total else 0,
            "stage_distribution": stage_summary,
            "category_stage_breakdown": {
                cat: {STAGE_LABELS.get(s, str(s)): c for s, c in stg.items()}
                for cat, stg in category_stage_counts.items()
            },
        },
        "failed_cases": failed,
        "all_cases": records,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"PHASE 4 DIAGNOSIS COMPLETE")
    print(f"{'='*70}")
    print(f"Total:   {total} | Passed: {total - n_fail} | Failed: {n_fail}")
    print(f"\nFAILURE STAGE DISTRIBUTION:")
    for row in stage_summary:
        print(f"  Stage {row['stage']} ({row['label']:28}): {row['count']:2d}  ({row['pct_of_failures']:.1f}%)")

    print(f"\nCATEGORY BREAKDOWN OF FAILURES:")
    for cat, stg in sorted(category_stage_counts.items()):
        total_cat  = sum(1 for r in records if r["category"] == cat)
        failed_cat = sum(v for v in stg.values())
        print(f"  {cat:25}: {failed_cat}/{total_cat} failed  -> stages: {stg}")

    print(f"\nFull diagnosis written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
