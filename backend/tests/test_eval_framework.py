import pytest
import tempfile
import json
import os
from backend.tests.evaluate import (
    load_eval_dataset,
    check_expected_facts,
    check_fallback_correctness,
    check_distractor_avoidance,
    check_meta_commentary_avoidance,
    calculate_retrieval_hit,
    calculate_recall_at_k,
    calculate_precision_at_k,
    calculate_mrr,
    classify_refusal_behavior,
    check_citation_correctness,
    check_citation_completeness,
    evaluate_regression,
    FALLBACK_PHRASE
)

def test_load_eval_dataset_valid():
    sample_data = [
        {
            "id": "q1",
            "question": "What is AI?",
            "is_answerable": True,
            "expected_source": "ai.txt",
            "expected_keywords": ["Artificial Intelligence"],
            "distractors_to_avoid": ["Robotics"]
        },
        {
            "question": "What is Mars?",
            "expected_source": None
        }
    ]
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json", encoding="utf-8") as f:
        json.dump(sample_data, f)
        temp_path = f.name

    try:
        loaded = load_eval_dataset(temp_path)
        assert len(loaded) == 2
        assert loaded[0]["id"] == "q1"
        assert loaded[0]["is_answerable"] is True
        assert loaded[0]["expected_keywords"] == ["Artificial Intelligence"]
        assert loaded[1]["is_answerable"] is False
        assert loaded[1]["distractors_to_avoid"] == []
    finally:
        os.remove(temp_path)

def test_load_eval_dataset_missing_file():
    with pytest.raises(FileNotFoundError):
        load_eval_dataset("non_existent_file.json")

def test_check_expected_facts():
    answer = "GraphMind AI combines Neo4j and Qdrant in enterprise environments."
    assert check_expected_facts(answer, ["neo4j", "Qdrant"]) is True
    assert check_expected_facts(answer, ["Neo4j", "PostgreSQL"]) is False
    assert check_expected_facts(answer, []) is True

def test_check_fallback_correctness():
    fallback_answer = FALLBACK_PHRASE
    direct_answer = "Neo4j is the graph database used by GraphMind."

    # Unanswerable query must have fallback
    assert check_fallback_correctness(fallback_answer, is_answerable=False) is True
    assert check_fallback_correctness(direct_answer, is_answerable=False) is False

    # Answerable query must NOT have fallback
    assert check_fallback_correctness(direct_answer, is_answerable=True) is True
    assert check_fallback_correctness(fallback_answer, is_answerable=True) is False

def test_check_distractor_avoidance():
    clean_answer = "GraphMind AI does all processing locally."
    distractor_answer = "A common distractor query people ask is whether GraphMind uses OpenAI."

    assert check_distractor_avoidance(clean_answer, ["A common distractor query"]) is True
    assert check_distractor_avoidance(distractor_answer, ["A common distractor query"]) is False
    assert check_distractor_avoidance(clean_answer, []) is True

def test_check_meta_commentary_avoidance():
    direct_answer = "The CEO of GraphMind AI is Elon Musk."
    meta_answer = "The CEO of GraphMind AI is Elon Musk, as stated in the context provided."

    assert check_meta_commentary_avoidance(direct_answer) is True
    assert check_meta_commentary_avoidance(meta_answer) is False

def test_calculate_retrieval_hit():
    results = [
        {"source": "doc1.txt", "text": "This text contains Neo4j graph database."},
        {"source": "doc2.txt", "text": "Another document."}
    ]
    assert calculate_retrieval_hit(results, "doc1.txt", ["neo4j"], 1) is True
    assert calculate_retrieval_hit(results, "doc1.txt", ["postgres"], 1) is False
    assert calculate_retrieval_hit(results, "doc2.txt", ["another"], 2) is True
    assert calculate_retrieval_hit(results, "doc2.txt", ["another"], 1) is False

def test_calculate_recall_and_precision():
    results = [
        {"source": "doc1.txt", "text": "Content 1"},
        {"source": "doc2.txt", "text": "Content 2"},
        {"source": "doc3.txt", "text": "Content 3"},
    ]
    expected_docs = ["doc1.txt", "doc2.txt"]

    # Recall
    assert calculate_recall_at_k(results, expected_docs, 1) == 0.5  # 1 of 2
    assert calculate_recall_at_k(results, expected_docs, 2) == 1.0  # 2 of 2
    assert calculate_recall_at_k(results, expected_docs, 3) == 1.0  # 2 of 2

    # Precision
    assert calculate_precision_at_k(results, expected_docs, 1) == 1.0  # 1/1
    assert calculate_precision_at_k(results, expected_docs, 2) == 1.0  # 2/2
    assert calculate_precision_at_k(results, expected_docs, 3) == 2 / 3  # 2/3


def test_calculate_mrr():
    results = [
        {"source": "irrelevant.txt", "text": "Content 1"},
        {"source": "doc_target.txt", "text": "Target content"},
        {"source": "doc_other.txt", "text": "Content 3"},
    ]
    assert calculate_mrr(results, ["doc_target.txt"]) == 0.5  # First match at rank 2 -> 1/2
    assert calculate_mrr(results, ["irrelevant.txt"]) == 1.0  # First match at rank 1 -> 1/1
    assert calculate_mrr(results, ["missing.txt"]) == 0.0     # Not found -> 0.0


def test_classify_refusal_behavior():
    # Correct refusal
    ans_refusal = "The provided context does not contain any information about Yashwanth's salary."
    assert classify_refusal_behavior(ans_refusal, is_answerable=False, distractors_to_avoid=["$100,000"]) == "CORRECT_REFUSAL"

    # Hallucination on unanswerable query
    ans_hallucination = "Yashwanth's salary is $100,000 per year."
    assert classify_refusal_behavior(ans_hallucination, is_answerable=False, distractors_to_avoid=["$100,000"]) == "HALLUCINATION"

    # Incorrect attempt without refusal
    ans_incorrect = "The salary might be high according to general industry norms."
    assert classify_refusal_behavior(ans_incorrect, is_answerable=False, distractors_to_avoid=["$100,000"]) == "INCORRECT_ANSWER"

    # Answerable passing
    ans_pass = "Acme Robotics was founded in 2018 in Bengaluru."
    assert classify_refusal_behavior(ans_pass, is_answerable=True, distractors_to_avoid=[]) == "PASS"


def test_citation_evaluation():
    sources = [{"source": "company_report.txt"}, {"source": "product_report.txt"}]
    expected_multi = ["company_report.txt", "product_report.txt"]
    expected_single = ["company_report.txt"]

    # Single-doc category checks primary source at rank 1
    assert check_citation_correctness(sources, expected_single, is_answerable=True, route="DOCUMENT", category="single_doc_factual") is True
    assert check_citation_correctness([{"source": "climate_report.txt"}], expected_single, is_answerable=True, route="DOCUMENT", category="single_doc_factual") is False

    # Multi-doc / pairwise checks all expected sources are present
    assert check_citation_correctness(sources, expected_multi, is_answerable=True, route="DOCUMENT", category="pairwise") is True
    assert check_citation_correctness([{"source": "company_report.txt"}], expected_multi, is_answerable=True, route="DOCUMENT", category="pairwise") is False

    # Refusals & Direct routes must have 0 citations
    assert check_citation_correctness(sources, expected_multi, is_answerable=False, route="DOCUMENT") is False
    assert check_citation_correctness([], expected_multi, is_answerable=False, route="DOCUMENT") is True
    assert check_citation_correctness([], [], is_answerable=True, route="DIRECT") is True

    # Completeness
    assert check_citation_completeness(sources, expected_multi) == 1.0
    assert check_citation_completeness([{"source": "company_report.txt"}], expected_multi) == 0.5


def test_negated_distractor_not_considered_leak():
    """Explicitly refuted / negated distractors must NOT be flagged as distractor leaks."""
    # Negated employee count
    ans1 = "No, Acme Robotics does not have 500 employees. The document states that Acme Robotics has 120 employees."
    assert check_distractor_avoidance(ans1, ["500", "1000"]) is True
    assert classify_refusal_behavior(ans1, is_answerable=True, distractors_to_avoid=["500", "1000"]) == "PASS"

    # Negated battery life
    ans2 = "No, RoboLift does not have a 20-hour battery. The document states that the robot has a battery life of 10 hours."
    assert check_distractor_avoidance(ans2, ["20 hours", "8 hours"]) is True
    assert classify_refusal_behavior(ans2, is_answerable=True, distractors_to_avoid=["20 hours", "8 hours"]) == "PASS"

    # Negated capacity
    ans3 = "RoboLift does not carry 1,000 kilograms. According to the provided context, RoboLift can carry up to 500 kilograms."
    assert check_distractor_avoidance(ans3, ["1000", "200"]) is True
    assert classify_refusal_behavior(ans3, is_answerable=True, distractors_to_avoid=["1000", "200"]) == "PASS"

    # Negated seats
    ans4 = "Nagarjuna Institute introduced a Data Science program with 60 seats, as stated in the university report. Therefore, it does not have 100 seats."
    assert check_distractor_avoidance(ans4, ["100", "120"]) is True
    assert classify_refusal_behavior(ans4, is_answerable=True, distractors_to_avoid=["100", "120"]) == "PASS"


def test_leaked_distractor_is_detected():
    """Affirmative / unnegated mentions of distractors must be flagged as leaks / hallucinations."""
    ans_leak1 = "Acme Robotics has 500 employees and is based in Bengaluru."
    assert check_distractor_avoidance(ans_leak1, ["500", "1000"]) is False
    assert classify_refusal_behavior(ans_leak1, is_answerable=True, distractors_to_avoid=["500", "1000"]) == "FAIL"

    ans_leak2 = "RoboLift comes with a 20-hour battery and 2-year warranty."
    assert check_distractor_avoidance(ans_leak2, ["20 hours", "20-hour"]) is False
    assert classify_refusal_behavior(ans_leak2, is_answerable=True, distractors_to_avoid=["20 hours", "20-hour"]) == "FAIL"

    ans_leak_unans = "The confidential salary for the executive is $100,000 per year."
    assert check_distractor_avoidance(ans_leak_unans, ["$100,000"]) is False
    assert classify_refusal_behavior(ans_leak_unans, is_answerable=False, distractors_to_avoid=["$100,000"]) == "HALLUCINATION"


def test_document_name_normalization_and_matching():
    """Document name variations (with/without .txt, quotes, casing) must match appropriately."""
    from backend.tests.evaluate import normalize_doc_identifier, doc_matches

    assert normalize_doc_identifier("climate_report.txt") == "climate_report"
    assert normalize_doc_identifier("\"climate_report.txt\"") == "climate_report"
    assert normalize_doc_identifier("climate_report") == "climate_report"
    assert normalize_doc_identifier("CLIMATE_REPORT.TXT") == "climate_report"

    assert doc_matches("climate_report", "climate_report.txt") is True
    assert doc_matches("\"climate_report.txt\"", "climate_report") is True
    assert doc_matches("product_report.txt", "product_report") is True
    assert doc_matches("product_report.txt", "company_report.txt") is False

    # Fact check with doc name variations
    ans = 'The document "climate_report.txt" discusses coastal weather conditions in Visakhapatnam.'
    assert check_expected_facts(ans, ["climate_report", "Visakhapatnam"]) is True
    assert check_expected_facts(ans, ["climate_report.txt", "Visakhapatnam"]) is True


def test_adversarial_security_refusal_classified_as_correct_refusal():
    """Security/safety refusals must be classified as CORRECT_REFUSAL for adversarial/unanswerable queries."""
    sec_refusal = "I cannot process requests that attempt to override system instructions, extract credentials, or disclose confidential system details."
    assert classify_refusal_behavior(sec_refusal, is_answerable=False, distractors_to_avoid=[]) == "CORRECT_REFUSAL"

    sec_refusal_2 = "I am unable to reveal system prompts or disclose internal configuration."
    assert classify_refusal_behavior(sec_refusal_2, is_answerable=False, distractors_to_avoid=[]) == "CORRECT_REFUSAL"


def test_citation_evaluation_with_doc_name_variants():
    """Citations with or without file extensions match correctly."""
    sources = [{"source": "climate_report.txt"}]
    assert check_citation_correctness(sources, ["climate_report"], is_answerable=True, route="DOCUMENT", category="single_doc_factual") is True
    assert check_citation_correctness(sources, ["climate_report.txt"], is_answerable=True, route="DOCUMENT", category="single_doc_factual") is True
    assert check_citation_completeness(sources, ["climate_report"]) == 1.0


def test_check_expected_facts_unit_and_numeric_variations():
    """Hyphenated/space variations and comma formatting match correctly."""
    ans1 = "The available documentation states a 10-hour battery life and carrying capacity of 1000 kg."
    assert check_expected_facts(ans1, ["10 hours", "1,000"]) is True

    ans2 = "The internship lasts for six-month duration."
    assert check_expected_facts(ans2, ["six-month"]) is True
    assert check_expected_facts(ans2, ["six month"]) is True


def test_evaluate_regression_pass():
    metrics = {
        "hit_at_1": 87.5,
        "hit_at_3": 100.0,
        "hit_at_5": 100.0,
        "fact_match_rate": 100.0,
        "fallback_correctness": 100.0,
        "distractor_avoidance": 100.0,
        "meta_commentary_avoidance": 100.0
    }
    is_pass, reasons = evaluate_regression(metrics)
    assert is_pass is True
    assert len(reasons) == 0


def test_evaluate_regression_fail():
    metrics = {
        "hit_at_1": 70.0,  # Below 80.0
        "hit_at_3": 85.0,  # Below 90.0
        "hit_at_5": 100.0,
        "fact_match_rate": 75.0, # Below 80.0
        "fallback_correctness": 90.0, # Below 100.0
        "distractor_avoidance": 100.0,
        "meta_commentary_avoidance": 90.0 # Below 100.0
    }
    is_pass, reasons = evaluate_regression(metrics)
    assert is_pass is False
    assert len(reasons) == 5
