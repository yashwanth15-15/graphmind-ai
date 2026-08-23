from dataclasses import dataclass
from typing import Optional

@dataclass
class RequestMetrics:
    request_id: str
    route: str
    model: str
    retrieved_chunks: int
    context_size_chars: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    total_estimated_tokens: int
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    selected_chunks: int = 0
    cache_hit: bool = False
