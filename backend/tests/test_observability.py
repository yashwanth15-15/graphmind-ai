import pytest
import json
from unittest.mock import patch, MagicMock

from backend.app.observability.metrics import estimate_tokens
from backend.app.observability.models import RequestMetrics
from backend.app.observability.logging import log_request_metrics

def test_estimate_tokens():
    # Roughly text length // 4
    assert estimate_tokens("hello") == 1
    assert estimate_tokens("hello world") == 2
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 400) == 100

def test_request_metrics_schema():
    metrics = RequestMetrics(
        request_id="123",
        route="DIRECT",
        model="test-model",
        retrieved_chunks=0,
        context_size_chars=0,
        estimated_input_tokens=10,
        estimated_output_tokens=20,
        total_estimated_tokens=30,
        retrieval_latency_ms=0.0,
        generation_latency_ms=100.0,
        total_latency_ms=150.0,
        cache_hit=False
    )
    assert metrics.request_id == "123"
    assert metrics.route == "DIRECT"

@patch("backend.app.observability.logging.logger")
def test_log_request_metrics(mock_logger):
    metrics = RequestMetrics(
        request_id="abc",
        route="DOCUMENT",
        model="qwen",
        retrieved_chunks=2,
        context_size_chars=500,
        estimated_input_tokens=125,
        estimated_output_tokens=50,
        total_estimated_tokens=175,
        retrieval_latency_ms=20.5,
        generation_latency_ms=500.1,
        total_latency_ms=550.0
    )
    log_request_metrics(metrics)
    
    mock_logger.info.assert_called_once()
    logged_json = mock_logger.info.call_args[0][0]
    data = json.loads(logged_json)
    
    assert data["request_id"] == "abc"
    assert data["route"] == "DOCUMENT"
    assert data["model"] == "qwen"
    assert data["retrieved_chunks"] == 2
    assert "context_size_chars" in data
    assert "total_latency_ms" in data
