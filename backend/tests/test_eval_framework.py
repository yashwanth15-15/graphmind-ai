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
