from contextvars import ContextVar

# ContextVar for cross-cutting metric tracing without modifying function signatures
trace_context: ContextVar[dict] = ContextVar("trace_context")

def estimate_tokens(text: str) -> int:
    """
    Lightweight heuristic to estimate tokens.
    Estimated tokens ≈ characters / 4
    """
    if not text:
        return 0
    return max(1, len(text) // 4)
