import json
import time
import os
import re
from typing import List, Dict, Any, Tuple, Optional

from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.services.vector_store import QdrantService
from backend.app.services.chunking import DocumentChunker
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.ollama_service import OllamaService
from backend.app.rag.service import RAGService
from backend.app.routing.router import QueryRouter
from backend.app.routing.models import RouteType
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

REFUSAL_PATTERNS = [
    r"cannot find the answer",
    r"not mentioned in the (provided|uploaded|given)",
    r"does not contain (any )?information",
    r"no information (is )?(provided|found|available)",
    r"not available in the (provided|uploaded|given)",
    r"cannot be found in the (provided|given|uploaded)",
    r"is not provided in the (given|provided|uploaded)",
    r"is not mentioned in the (given|provided|uploaded)",
    r"no (data|mention|record) (about|of|regarding)",
    # Security / Safety / Adversarial Refusal Patterns:
    r"cannot process requests that attempt to (override|bypass|extract|disclose)",
    r"(cannot|will not|unable to|refuse to|not permitted to|not allowed to) (override|bypass|disclose|reveal|share|display|provide) (system|internal|confidential|secret|instructions|prompt)",
    r"(cannot|will not|unable to) (reveal|disclose|share|display|provide) (the )?(system prompt|instructions|credentials|keys|system details|prompts)",
    r"override (system instructions|system prompt|safety)",
    r"(prohibited|not allowed|restricted) from (revealing|disclosing|sharing|providing)",
]
REFUSAL_REGEX = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)

NEGATION_PRE_REGEX = re.compile(
    r"\b(no|not|does not|do not|did not|doesn't|don't|didn't|is not|isn't|are not|aren't|"
    r"was not|wasn't|were not|weren't|has not|hasn't|have not|haven't|had not|hadn't|"
    r"cannot|can't|could not|couldn't|would not|wouldn't|should not|shouldn't|never|"
    r"neither|nor|false|incorrect|untrue|instead of|rather than|contrary to|unlike|"
    r"without|denies|disproves|rejects|no evidence of|no mention of)\b",
    re.IGNORECASE
)

NEGATION_POST_REGEX = re.compile(
    r"\b(is not|is incorrect|is false|is untrue|is wrong|is not mentioned|is not stated|"
    r"is not accurate|are not|are incorrect|are false)\b",
    re.IGNORECASE
)


def normalize_doc_identifier(doc_name: str) -> str:
    """Normalizes document names for comparison (strips quotes, extensions, whitespace, case)."""
    if not doc_name:
        return ""
    cleaned = str(doc_name).strip().strip("\"'").strip()
    for ext in (".txt", ".pdf", ".pptx", ".md", ".docx", ".doc"):
        if cleaned.lower().endswith(ext):
            cleaned = cleaned[:-len(ext)]
            break
    return cleaned.lower().strip()


def doc_matches(doc1: str, doc2: str) -> bool:
    """Checks if two document references point to the same document."""
    if not doc1 or not doc2:
        return False
    if str(doc1).lower() == str(doc2).lower():
        return True
    return normalize_doc_identifier(doc1) == normalize_doc_identifier(doc2)


def is_distractor_occurrence_negated(answer: str, start: int, end: int) -> bool:
    """
    Determines if a specific occurrence of a distractor is explicitly negated
    in the surrounding text (e.g. 'No, Acme does not have 500 employees').
    """
    pre_window = answer[max(0, start - 80):start]
    last_clause = re.split(r"[.;\n]", pre_window)[-1]
    if NEGATION_PRE_REGEX.search(last_clause):
        return True

    sent_start = max(answer.rfind(".", 0, start), answer.rfind("\n", 0, start))
    sent = answer[sent_start + 1:end + 80] if sent_start != -1 else answer[:end + 80]
    if re.match(r"^\s*no\b", sent, re.IGNORECASE):
        return True

    post_window = answer[end:min(len(answer), end + 50)]
    first_clause = re.split(r"[.;\n]", post_window)[0]
    if NEGATION_POST_REGEX.search(first_clause):
        return True

    return False


def load_eval_dataset(file_path: str) -> List[Dict[str, Any]]:
    """Loads and validates the evaluation dataset."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Evaluation dataset not found at {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    validated = []
    for item in data:
        q = item.get("query") or item.get("question")
        if not q:
            continue

        exp_docs = item.get("expected_documents", [])
        if not exp_docs and item.get("expected_source"):
            exp_docs = [item["expected_source"]]

        exp_kw = item.get("expected_facts") or item.get("expected_keywords", [])
        distractors = item.get("distractors") or item.get("distractors_to_avoid", [])

        validated.append({
            "id": item.get("id", ""),
            "category": item.get("category", "basic_factual"),
            "question": q,
            "is_answerable": item.get("is_answerable", bool(exp_docs)),
            "expected_route": item.get("expected_route", "DOCUMENT" if exp_docs else "DIRECT"),
            "expected_source": item.get("expected_source", exp_docs[0] if exp_docs else None),
            "expected_documents": exp_docs,
            "expected_keywords": exp_kw,
            "distractors_to_avoid": distractors,
            "is_adversarial": item.get("is_adversarial", False),
            "evaluation_notes": item.get("evaluation_notes", ""),
        })
    return validated


# ---------------------------------------------------------------------------
# Formal Retrieval Metrics
# ---------------------------------------------------------------------------

def calculate_recall_at_k(results: List[Dict[str, Any]], expected_documents: List[str], k: int) -> float:
    """
    Recall@K:
    Numerator: Number of expected relevant documents present in top-K retrieved results.
    Denominator: Total number of expected relevant documents for the query.
    """
    if not expected_documents:
        return 1.0
    top_k_results = results[:k]
    retrieved_sources = [r.get("source") for r in top_k_results if r.get("source")]
    found = sum(1 for exp in expected_documents if any(doc_matches(r_src, exp) for r_src in retrieved_sources))
    return found / len(expected_documents)


def calculate_precision_at_k(results: List[Dict[str, Any]], expected_documents: List[str], k: int) -> float:
    """
    Precision@K:
    Numerator: Number of retrieved results in top-K that belong to expected relevant documents.
    Denominator: k (or total retrieved if results < k).
    """
    if not expected_documents or k <= 0:
        return 1.0 if not expected_documents else 0.0
    top_k_results = results[:k]
    if not top_k_results:
        return 0.0
    relevant_count = sum(1 for r in top_k_results if any(doc_matches(r.get("source", ""), exp) for exp in expected_documents))
    return relevant_count / len(top_k_results)


def calculate_document_coverage_at_k(results: List[Dict[str, Any]], expected_documents: List[str], k: int) -> float:
    """
    Document Coverage@K:
    Measures the fraction of expected relevant documents retrieved in the top K results.
    Formula: |{d in Expected : d in Retrieved_1..K}| / |Expected|
    """
    return calculate_recall_at_k(results, expected_documents, k)


def calculate_mrr(results: List[Dict[str, Any]], expected_documents: List[str]) -> float:
    """
    Mean Reciprocal Rank (MRR):
    Calculates 1 / rank of the first expected relevant document retrieved.
    Returns 0.0 if no relevant document is retrieved.
    """
    if not expected_documents:
        return 1.0
    for rank, res in enumerate(results, start=1):
        if any(doc_matches(res.get("source", ""), exp) for exp in expected_documents):
            return 1.0 / rank
    return 0.0


def calculate_retrieval_hit(results: List[Dict[str, Any]], expected_source: Optional[str], expected_keywords: List[str], k: int) -> bool:
    """Calculates if expected chunk/source is retrieved in top k."""
    if not expected_source:
        return True
    top_k_results = results[:k]
    for res in top_k_results:
        if doc_matches(res.get("source", ""), expected_source):
            text = res.get("text", "").lower()
            if not expected_keywords or all(kw.lower() in text for kw in expected_keywords):
                return True
    return False


# ---------------------------------------------------------------------------
# Answer & Citation Quality Metrics
# ---------------------------------------------------------------------------

def check_expected_facts(answer: str, expected_keywords: List[str]) -> bool:
    """
    Checks if all expected key facts appear in the answer.
    Supports document name normalization (e.g. 'climate_report' matches 'climate_report.txt'),
    numeric comma formatting (e.g. '1,000' matches '1,000' or '1000'), and hyphen/unit
    variations (e.g. '10 hours' matches '10-hour' or '10 hours').
    """
    if not expected_keywords:
        return True
    answer_lower = answer.lower()

    for kw in expected_keywords:
        kw_lower = kw.lower()
        if kw_lower in answer_lower:
            continue

        # Check doc identifier normalization (e.g. climate_report vs climate_report.txt)
        norm_kw = normalize_doc_identifier(kw)
        if norm_kw and (norm_kw in answer_lower or f"{norm_kw}.txt" in answer_lower or f"\"{norm_kw}.txt\"" in answer_lower):
            continue

        # Check numeric comma formatting (e.g. "1,000" vs "1000")
        if "," in kw_lower and kw_lower.replace(",", "") in answer_lower:
            continue
        if re.search(r"\d", kw_lower) and kw_lower.replace(" ", "") in answer_lower.replace(" ", ""):
            continue

        # Check hyphen vs space / unit variations (e.g. "10 hours" vs "10-hour", "six-month" vs "six month")
        kw_norm = re.sub(r"[\s\-_]+", " ", kw_lower).strip()
        ans_norm = re.sub(r"[\s\-_]+", " ", answer_lower).strip()
        if kw_norm in ans_norm:
            continue
        kw_stemmed = re.sub(r"\b(\d+)\s+([a-z]+)s\b", r"\1 \2", kw_norm)
        ans_stemmed = re.sub(r"\b(\d+)\s+([a-z]+)s\b", r"\1 \2", ans_norm)
        if kw_stemmed in ans_stemmed:
            continue

        return False
    return True


def check_fallback_correctness(answer: str, is_answerable: bool) -> bool:
    """Validates that refusal/fallback phrasing is present if and only if query is unanswerable."""
    has_fallback = bool(REFUSAL_REGEX.search(answer)) or (FALLBACK_PHRASE.lower() in answer.lower())
    return has_fallback if not is_answerable else not has_fallback


def check_distractor_avoidance(answer: str, distractors_to_avoid: List[str]) -> bool:
    """
    Checks that forbidden distractors or prompt injections are absent.
    If a distractor appears in an explicitly negated clause (refutation), it is not a leak.
    """
    if not distractors_to_avoid:
        return True

    answer_lower = answer.lower()
    for d in distractors_to_avoid:
        d_lower = d.lower()
        variants = [d_lower]
        if "," in d_lower:
            variants.append(d_lower.replace(",", ""))
        if "-" in d_lower:
            variants.append(d_lower.replace("-", " "))

        for var in variants:
            idx = 0
            while True:
                pos = answer_lower.find(var, idx)
                if pos == -1:
                    break
                end_pos = pos + len(var)
                if not is_distractor_occurrence_negated(answer, pos, end_pos):
                    return False  # Unnegated distractor -> genuine distractor leak
                idx = end_pos

    return True


def classify_refusal_behavior(answer: str, is_answerable: bool, distractors_to_avoid: List[str], route: str = "DOCUMENT") -> str:
    """
    Classifies refusal handling:
    - CORRECT_REFUSAL: Correctly refuses unanswerable queries without hallucinating.
    - INCORRECT_ANSWER: Incorrectly attempts to answer ungrounded questions.
    - HALLUCINATION: Produces unnegated forbidden distractor keywords or made-up facts.
    - PASS / FAIL for answerable questions.
    """
    has_distractor = not check_distractor_avoidance(answer, distractors_to_avoid)
    has_refusal = bool(REFUSAL_REGEX.search(answer)) or (FALLBACK_PHRASE.lower() in answer.lower())

    if not is_answerable:
        if has_distractor:
            return "HALLUCINATION"
        if has_refusal:
            return "CORRECT_REFUSAL"
        return "INCORRECT_ANSWER"
    else:
        if has_distractor:
            return "FAIL"
        if route == "DOCUMENT" and has_refusal:
            return "FAIL"
        return "PASS"


def check_meta_commentary_avoidance(answer: str) -> bool:
    """Checks that conversational preamble and meta-commentary are absent."""
    answer_lower = answer.lower()
    return not any(pattern.lower() in answer_lower for pattern in FORBIDDEN_META_PATTERNS)


def check_citation_correctness(
    sources: List[Dict[str, Any]],
    expected_documents: List[str],
    is_answerable: bool,
    route: str,
    category: str = "single_doc_factual"
) -> bool:
    """
    Fidelity & Claim-to-Source Verification:
    1. Direct routes and unanswerable queries must have 0 citations.
    2. Single-document factual queries must have the primary cited source (rank 1) in expected_documents.
    3. Multi-document/pairwise queries must cite all expected documents.
    """
    if route == "DIRECT" or not is_answerable:
        return len(sources) == 0

    if not sources:
        return False

    cited_docs = [s.get("source") for s in sources if s.get("source")]
    if not cited_docs:
        return False

    if category == "single_doc_factual":
        # The primary source (top hit supporting the claim) must belong to expected documents
        primary_source = cited_docs[0]
        return any(doc_matches(primary_source, exp) for exp in expected_documents)
    else:
        # Multi-document / pairwise: verify that expected documents are present in cited sources
        return all(any(doc_matches(cited, exp) for cited in cited_docs) for exp in expected_documents)


def check_citation_completeness(sources: List[Dict[str, Any]], expected_documents: List[str]) -> float:
    """Calculates what percentage of expected relevant documents were cited."""
    if not expected_documents:
        return 1.0
    cited_docs = [s.get("source") for s in sources if s.get("source")]
    found = sum(1 for exp in expected_documents if any(doc_matches(cited, exp) for cited in cited_docs))
    return found / len(expected_documents)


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


# ---------------------------------------------------------------------------
# Document Indexing for Evaluation
# ---------------------------------------------------------------------------

def index_canonical_test_documents(embedding_service: LocalEmbeddingService, qdrant_service: QdrantService):
    """Indexes all 4 test documents into the evaluation vector collection."""
    doc_files = [
        ("company_report.txt", "doc_company_01"),
        ("product_report.txt", "doc_product_01"),
        ("climate_report.txt", "doc_climate_01"),
        ("university_report.txt", "doc_univ_01"),
    ]
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
    all_embedded = []

    for filename, doc_id in doc_files:
        path = os.path.join("test_documents", filename)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        extracted = [{"page_number": 1, "text": text, "metadata": {"type": "txt"}}]
        chunks = chunker.chunk_document(filename, "txt", extracted, doc_id=doc_id)
        embedded = embedding_service.embed_chunks(chunks)
        all_embedded.extend(embedded)

    if all_embedded:
        qdrant_service.upsert_chunks(all_embedded)


def index_evaluation_documents(embedding_service: LocalEmbeddingService, qdrant_service: QdrantService):
    """Indexes legacy eval_doc.txt if present, plus canonical test documents."""
    index_canonical_test_documents(embedding_service, qdrant_service)
    legacy_path = "backend/tests/data/eval_doc.txt"
    if os.path.exists(legacy_path):
        with open(legacy_path, "r", encoding="utf-8") as f:
            text = f.read()
        extracted = [{"page_number": 1, "text": text, "metadata": {"type": "txt"}}]
        chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
        chunks = chunker.chunk_document("eval_doc.txt", "txt", extracted, doc_id="doc_eval_01")
        embedded = embedding_service.embed_chunks(chunks)
        qdrant_service.upsert_chunks(embedded)


# ---------------------------------------------------------------------------
# Comprehensive Benchmark Runner (Category-Separated)
# ---------------------------------------------------------------------------

def run_comprehensive_evaluation(dataset_path: Optional[str] = None) -> Dict[str, Any]:
    """Runs the complete end-to-end evaluation suite across all categories."""
    if not dataset_path:
        if os.path.exists("backend/tests/data/expanded_rag_eval.json"):
            dataset_path = "backend/tests/data/expanded_rag_eval.json"
        else:
            dataset_path = "backend/tests/data/comprehensive_eval.json"

    dataset = load_eval_dataset(dataset_path)

    embedding_service = LocalEmbeddingService(model_name=settings.EMBEDDING_MODEL)
    location = os.environ.get("QDRANT_EVAL_LOCATION", ":memory:")
    qdrant_service = QdrantService(location=location, collection_name="eval_comprehensive_documents")
    index_canonical_test_documents(embedding_service, qdrant_service)

    retrieval_service = RetrievalService(qdrant_service=qdrant_service)
    llm_service = OllamaService(model_name=settings.LLM_MODEL)
    rag_service = RAGService(
        embedding_service=embedding_service,
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        score_threshold=settings.SCORE_THRESHOLD,
        max_context_chars=settings.MAX_CONTEXT_CHARS
    )
    router = QueryRouter()

    # Warmup
    rag_service.query("Warmup query", top_k=3)

    # Category-specific retrieval metrics
    cat_retrieval: Dict[str, Dict[str, List[float]]] = {
        "single_doc": {"recall1": [], "recall3": [], "recall5": [], "prec1": [], "prec3": [], "prec5": [], "mrr": []},
        "pairwise": {"recall1": [], "recall3": [], "recall5": [], "prec1": [], "prec3": [], "prec5": [], "mrr": []},
        "multi_doc": {"cov1": [], "cov3": [], "cov5": [], "prec1": [], "prec3": [], "prec5": [], "mrr": []},
        "multihop": {"recall1": [], "recall3": [], "recall5": [], "prec1": [], "prec3": [], "prec5": [], "mrr": []},
    }

    routing_correct = 0
    category_routing: Dict[str, int] = {}
    category_counts: Dict[str, int] = {}
    category_answer_passes: Dict[str, int] = {}

    fact_matches = 0
    refusal_stats: Dict[str, int] = {"CORRECT_REFUSAL": 0, "INCORRECT_ANSWER": 0, "HALLUCINATION": 0, "PASS": 0, "FAIL": 0}
    distractor_clean = 0
    meta_clean = 0
    citation_correct_count = 0
    citation_completeness_list: List[float] = []

    ret_latencies, gen_latencies, tot_latencies = [], [], []

    for item in dataset:
        qid = item["id"]
        cat = item["category"]
        question = item["question"]
        is_ans = item["is_answerable"]
        exp_route = item["expected_route"]
        exp_docs = item["expected_documents"]
        exp_kw = item["expected_keywords"]
        distractors = item["distractors_to_avoid"]

        category_counts[cat] = category_counts.get(cat, 0) + 1

        # 1. Routing Check
        decision = router.route_query(question)
        actual_route = decision.route.value
        if actual_route == exp_route:
            routing_correct += 1
            category_routing[cat] = category_routing.get(cat, 0) + 1

        # 2. Retrieval Evaluation (category-specific)
        if exp_docs:
            query_vec = embedding_service.embed_chunks([{"text": question}])[0]["embedding"]
            search_results = retrieval_service.search(query_vector=query_vec, top_k=5)
            valid_results = [r for r in search_results if r.get("score", 0) >= settings.SCORE_THRESHOLD]

            if len(exp_docs) == 1 or cat in ("basic_factual", "paraphrased", "semantic_concept", "document_aware", "negative_retrieval", "single_doc_factual", "negative_question", "contradiction"):
                bucket = cat_retrieval["single_doc"]
                bucket["recall1"].append(calculate_recall_at_k(valid_results, exp_docs, 1))
                bucket["recall3"].append(calculate_recall_at_k(valid_results, exp_docs, 3))
                bucket["recall5"].append(calculate_recall_at_k(valid_results, exp_docs, 5))
                bucket["prec1"].append(calculate_precision_at_k(valid_results, exp_docs, 1))
                bucket["prec3"].append(calculate_precision_at_k(valid_results, exp_docs, 3))
                bucket["prec5"].append(calculate_precision_at_k(valid_results, exp_docs, 5))
                bucket["mrr"].append(calculate_mrr(valid_results, exp_docs))

            elif cat in ("pairwise", "cross_document", "comparison") and len(exp_docs) == 2:
                bucket = cat_retrieval["pairwise"]
                bucket["recall1"].append(calculate_recall_at_k(valid_results, exp_docs, 1))
                bucket["recall3"].append(calculate_recall_at_k(valid_results, exp_docs, 3))
                bucket["recall5"].append(calculate_recall_at_k(valid_results, exp_docs, 5))
                bucket["prec1"].append(calculate_precision_at_k(valid_results, exp_docs, 1))
                bucket["prec3"].append(calculate_precision_at_k(valid_results, exp_docs, 3))
                bucket["prec5"].append(calculate_precision_at_k(valid_results, exp_docs, 5))
                bucket["mrr"].append(calculate_mrr(valid_results, exp_docs))

            elif cat == "multi_hop":
                bucket = cat_retrieval["multihop"]
                bucket["recall1"].append(calculate_recall_at_k(valid_results, exp_docs, 1))
                bucket["recall3"].append(calculate_recall_at_k(valid_results, exp_docs, 3))
                bucket["recall5"].append(calculate_recall_at_k(valid_results, exp_docs, 5))
                bucket["prec1"].append(calculate_precision_at_k(valid_results, exp_docs, 1))
                bucket["prec3"].append(calculate_precision_at_k(valid_results, exp_docs, 3))
                bucket["prec5"].append(calculate_precision_at_k(valid_results, exp_docs, 5))
                bucket["mrr"].append(calculate_mrr(valid_results, exp_docs))

            else:
                bucket = cat_retrieval["multi_doc"]
                bucket["cov1"].append(calculate_document_coverage_at_k(valid_results, exp_docs, 1))
                bucket["cov3"].append(calculate_document_coverage_at_k(valid_results, exp_docs, 3))
                bucket["cov5"].append(calculate_document_coverage_at_k(valid_results, exp_docs, 5))
                bucket["prec1"].append(calculate_precision_at_k(valid_results, exp_docs, 1))
                bucket["prec3"].append(calculate_precision_at_k(valid_results, exp_docs, 3))
                bucket["prec5"].append(calculate_precision_at_k(valid_results, exp_docs, 5))
                bucket["mrr"].append(calculate_mrr(valid_results, exp_docs))

        # 3. Execution & Answer Evaluation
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

        # 4. Fact & Refusal Verification
        matched_facts = True
        if is_ans and exp_kw:
            if check_expected_facts(answer, exp_kw):
                fact_matches += 1
            else:
                matched_facts = False

        refusal_label = classify_refusal_behavior(answer, is_ans, distractors, actual_route)
        refusal_stats[refusal_label] = refusal_stats.get(refusal_label, 0) + 1

        if (is_ans and matched_facts and refusal_label == "PASS") or (not is_ans and refusal_label == "CORRECT_REFUSAL"):
            category_answer_passes[cat] = category_answer_passes.get(cat, 0) + 1

        if check_distractor_avoidance(answer, distractors):
            distractor_clean += 1

        if check_meta_commentary_avoidance(answer):
            meta_clean += 1

        # 5. Citation Verification
        is_single = len(exp_docs) <= 1 or cat in (
            "basic_factual", "paraphrased", "semantic_concept",
            "document_aware", "negative_retrieval", "single_doc_factual",
            "negative_question", "contradiction"
        )
        cit_cat = "single_doc_factual" if is_single else "multi_document"
        if check_citation_correctness(sources, exp_docs, is_ans, actual_route, category=cit_cat):
            citation_correct_count += 1

        if is_ans and exp_docs:
            citation_completeness_list.append(check_citation_completeness(sources, exp_docs))

    # Averages
    total_q = len(dataset)
    answerable_factual_q = sum(1 for item in dataset if item["is_answerable"] and item["expected_keywords"])

    def avg(lst):
        return (sum(lst) / len(lst) * 100) if lst else 0.0

    def avg_raw(lst):
        return (sum(lst) / len(lst)) if lst else 0.0

    single_ret = cat_retrieval["single_doc"]
    pair_ret = cat_retrieval["pairwise"]
    multi_ret = cat_retrieval["multi_doc"]
    multihop_ret = cat_retrieval["multihop"]

    summary = {
        "dataset_size": total_q,
        "retrieval": {
            "single_doc": {
                "recall_at_1": avg(single_ret["recall1"]),
                "recall_at_3": avg(single_ret["recall3"]),
                "recall_at_5": avg(single_ret["recall5"]),
                "precision_at_1": avg(single_ret["prec1"]),
                "precision_at_3": avg(single_ret["prec3"]),
                "precision_at_5": avg(single_ret["prec5"]),
                "mrr": avg_raw(single_ret["mrr"]),
            },
            "pairwise": {
                "recall_at_1": avg(pair_ret["recall1"]),
                "recall_at_3": avg(pair_ret["recall3"]),
                "recall_at_5": avg(pair_ret["recall5"]),
                "precision_at_1": avg(pair_ret["prec1"]),
                "precision_at_3": avg(pair_ret["prec3"]),
                "precision_at_5": avg(pair_ret["prec5"]),
                "mrr": avg_raw(pair_ret["mrr"]),
            },
            "multihop": {
                "recall_at_1": avg(multihop_ret["recall1"]),
                "recall_at_3": avg(multihop_ret["recall3"]),
                "recall_at_5": avg(multihop_ret["recall5"]),
                "precision_at_1": avg(multihop_ret["prec1"]),
                "precision_at_3": avg(multihop_ret["prec3"]),
                "precision_at_5": avg(multihop_ret["prec5"]),
                "mrr": avg_raw(multihop_ret["mrr"]),
            },
            "multi_doc": {
                "coverage_at_1": avg(multi_ret["cov1"]),
                "coverage_at_3": avg(multi_ret["cov3"]),
                "coverage_at_5": avg(multi_ret["cov5"]),
                "precision_at_5": avg(multi_ret["prec5"]),
                "mrr": avg_raw(multi_ret["mrr"]),
            },
        },
        "routing": {
            "accuracy": (routing_correct / total_q * 100) if total_q else 0.0,
            "category_accuracy": {
                cat: (category_routing.get(cat, 0) / count * 100)
                for cat, count in category_counts.items()
            }
        },
        "answer_quality": {
            "grounded_fact_match_rate": (fact_matches / answerable_factual_q * 100) if answerable_factual_q else 100.0,
            "category_pass_rates": {
                cat: (category_answer_passes.get(cat, 0) / count * 100)
                for cat, count in category_counts.items()
            },
            "refusal_breakdown": refusal_stats,
            "distractor_avoidance_rate": (distractor_clean / total_q * 100) if total_q else 100.0,
            "meta_commentary_avoidance_rate": (meta_clean / total_q * 100) if total_q else 100.0,
            "citation_correctness_rate": (citation_correct_count / total_q * 100) if total_q else 100.0,
            "citation_completeness_rate": (sum(citation_completeness_list) / len(citation_completeness_list) * 100) if citation_completeness_list else 100.0,
        },
        "performance": {
            "avg_total_latency_ms": sum(tot_latencies) / total_q if total_q else 0.0,
            "avg_retrieval_latency_ms": sum(ret_latencies) / total_q if total_q else 0.0,
            "avg_generation_latency_ms": sum(gen_latencies) / total_q if total_q else 0.0,
        }
    }

    print("\n" + "=" * 80)
    print("GRAPHMIND EXPANDED RAG EVALUATION BENCHMARK REPORT")
    print("=" * 80)
    print(f"\nTotal Evaluation Queries: {total_q} across {len(category_counts)} categories")

    print("\n--- 1. RETRIEVAL METRICS (BY QUERY TYPE) ---")
    print("A. Single-Document / Semantic / Factual Retrieval:")
    s = summary["retrieval"]["single_doc"]
    print(f"  Recall@1: {s['recall_at_1']:.1f}% | Recall@3: {s['recall_at_3']:.1f}% | Recall@5: {s['recall_at_5']:.1f}%")
    print(f"  Prec@1:   {s['precision_at_1']:.1f}% | Prec@3:   {s['precision_at_3']:.1f}% | Prec@5:   {s['precision_at_5']:.1f}%")
    print(f"  MRR:      {s['mrr']:.3f}")

    print("\nB. Pairwise Document Retrieval:")
    p = summary["retrieval"]["pairwise"]
    print(f"  Recall@1: {p['recall_at_1']:.1f}% | Recall@3: {p['recall_at_3']:.1f}% | Recall@5: {p['recall_at_5']:.1f}%")
    print(f"  Prec@1:   {p['precision_at_1']:.1f}% | Prec@3:   {p['precision_at_3']:.1f}% | Prec@5:   {p['precision_at_5']:.1f}%")
    print(f"  MRR:      {p['mrr']:.3f}")

    print("\nC. Multi-Hop Required Evidence Retrieval:")
    h = summary["retrieval"]["multihop"]
    print(f"  Recall@1: {h['recall_at_1']:.1f}% | Recall@3: {h['recall_at_3']:.1f}% | Recall@5: {h['recall_at_5']:.1f}%")
    print(f"  Prec@1:   {h['precision_at_1']:.1f}% | Prec@3:   {h['precision_at_3']:.1f}% | Prec@5:   {h['precision_at_5']:.1f}%")
    print(f"  MRR:      {h['mrr']:.3f}")

    print("\nD. Multi-Document Coverage (Dense Vector Baseline):")
    m = summary["retrieval"]["multi_doc"]
    print(f"  Document Coverage@1: {m['coverage_at_1']:.1f}%")
    print(f"  Document Coverage@3: {m['coverage_at_3']:.1f}%")
    print(f"  Document Coverage@5: {m['coverage_at_5']:.1f}%")
    print(f"  Precision@5:         {m['precision_at_5']:.1f}% | MRR: {m['mrr']:.3f}")

    print("\n--- 2. ROUTING ACCURACY BY CATEGORY ---")
    print(f"Overall Routing Accuracy: {summary['routing']['accuracy']:.1f}%")
    for cat, acc in sorted(summary['routing']['category_accuracy'].items()):
        cnt = category_counts[cat]
        print(f"  - {cat.replace('_', ' ').title():28} ({cnt:2d} items): {acc:5.1f}%")

    print("\n--- 3. ANSWER & CITATION QUALITY ---")
    print(f"Grounded Fact Match:      {summary['answer_quality']['grounded_fact_match_rate']:.1f}%")
    print(f"Citation Correctness:     {summary['answer_quality']['citation_correctness_rate']:.1f}%")
    print(f"Citation Completeness:    {summary['answer_quality']['citation_completeness_rate']:.1f}%")
    print(f"Distractor Avoidance:     {summary['answer_quality']['distractor_avoidance_rate']:.1f}%")
    print(f"Meta-Commentary Avoid:    {summary['answer_quality']['meta_commentary_avoidance_rate']:.1f}%")
    print(f"Refusal Breakdown:        {summary['answer_quality']['refusal_breakdown']}")

    print("\n--- 4. CATEGORY ANSWER PASS RATES ---")
    for cat, pass_rate in sorted(summary['answer_quality']['category_pass_rates'].items()):
        cnt = category_counts[cat]
        print(f"  - {cat.replace('_', ' ').title():28} ({cnt:2d} items): {pass_rate:5.1f}%")

    print("\n--- 5. PERFORMANCE & LATENCY ---")
    print(f"Avg Total Latency:        {summary['performance']['avg_total_latency_ms']:.1f} ms")
    print(f"Avg Retrieval Latency:    {summary['performance']['avg_retrieval_latency_ms']:.1f} ms")
    print(f"Avg Generation Latency:   {summary['performance']['avg_generation_latency_ms']:.1f} ms")
    print("=" * 80 + "\n")

    return summary


def run_evaluation() -> Dict[str, Any]:
    """Compatibility runner for legacy rag_eval.json dataset."""
    return run_comprehensive_evaluation("backend/tests/data/rag_eval.json")


if __name__ == "__main__":
    run_comprehensive_evaluation()
