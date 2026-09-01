from fastapi import APIRouter, HTTPException, status, Request, Response
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import time
import json
import asyncio
import hashlib

from backend.app.core.config import settings
from backend.app.core.services import (
    embedding_service,
    qdrant_service,
    retrieval_service,
    llm_service,
    rag_service,
    cache_service,
)
from backend.app.routing.router import QueryRouter
from backend.app.routing.models import RouteType, RouteDecision
from backend.app.routing.arithmetic import evaluate_arithmetic, format_arithmetic_result
from backend.app.security.validator import SecurityValidator
from backend.app.routers.rag import RAGSource
from backend.app.observability.models import RequestMetrics
from backend.app.observability.metrics import estimate_tokens, trace_context
from backend.app.observability.logging import log_request_metrics

router = APIRouter(prefix="/api/v1/query", tags=["Unified Query"])

query_router = QueryRouter()
security_validator = SecurityValidator()

def get_cache_key(query: str, top_k: int, doc_id: Optional[str] = None, filter_conditions: Optional[Dict[str, Any]] = None, session_id: Optional[str] = None) -> str:
    norm_query = query.strip()
    effective_doc_id = doc_id or (filter_conditions or {}).get("doc_id")
    norm_filters = json.dumps(filter_conditions, sort_keys=True) if filter_conditions else ""
    return hashlib.md5(f"unified:{norm_query}:{top_k}:{effective_doc_id}:{norm_filters}:{session_id or ''}".encode()).hexdigest()

class UnifiedQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's question.")
    top_k: int = Field(5, ge=1, le=20, description="Number of context chunks to retrieve if routed to DOCUMENT.")
    doc_id: Optional[str] = Field(None, description="Optional doc_id filter if routed to DOCUMENT.")
    filter_conditions: Optional[Dict[str, Any]] = Field(None, description="Optional metadata filter conditions.")
    session_id: Optional[str] = Field(None, description="Optional session/conversation identifier for context.")

class UnifiedQueryResponse(BaseModel):
    query: str
    answer: str
    route_decision: RouteDecision
    sources: List[RAGSource] = []

@router.post("", response_model=UnifiedQueryResponse)
async def unified_query(request: UnifiedQueryRequest, req: Request, response: Response):
    if not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty"
        )
        
    t_start = time.perf_counter()
    request_id = getattr(req.state, "request_id", "unknown")
    
    response.headers["X-Cache"] = "MISS"
    effective_doc_id = request.doc_id or (request.filter_conditions or {}).get("doc_id")
    cache_key = get_cache_key(request.query, request.top_k, effective_doc_id, request.filter_conditions, request.session_id)
    cached_response = cache_service.get(cache_key)
    
    if cached_response:
        response.headers["X-Cache"] = "HIT"
        if request.session_id:
            from backend.app.core.services import memory_manager
            memory_manager.add_turn(request.session_id, request.query, cached_response.answer)
        total_latency = (time.perf_counter() - t_start) * 1000
        metrics = RequestMetrics(
            request_id=request_id,
            route=cached_response.route_decision.route.value,
            model=settings.LLM_MODEL,
            retrieved_chunks=len(cached_response.sources),
            selected_chunks=len(cached_response.sources),
            context_size_chars=0,
            estimated_input_tokens=0,
            estimated_output_tokens=0,
            total_estimated_tokens=0,
            retrieval_latency_ms=0.0,
            generation_latency_ms=0.0,
            total_latency_ms=total_latency,
            cache_hit=True
        )
        log_request_metrics(metrics)
        return cached_response
    
    try:
        # Pre-retrieval Security Guardrail
        is_threat, threat_reason = security_validator.check_query_security(request.query)
        if is_threat:
            total_latency = (time.perf_counter() - t_start) * 1000
            decision = RouteDecision(
                route=RouteType.DIRECT,
                confidence=1.0,
                reason=f"Security guardrail: {threat_reason}"
            )
            metrics = RequestMetrics(
                request_id=request_id,
                route=decision.route.value,
                model="security_guardrail",
                retrieved_chunks=0,
                selected_chunks=0,
                context_size_chars=0,
                estimated_input_tokens=estimate_tokens(request.query),
                estimated_output_tokens=estimate_tokens(security_validator.SAFE_REFUSAL_MESSAGE),
                total_estimated_tokens=estimate_tokens(request.query) + estimate_tokens(security_validator.SAFE_REFUSAL_MESSAGE),
                retrieval_latency_ms=0.0,
                generation_latency_ms=0.0,
                total_latency_ms=total_latency,
                cache_hit=False
            )
            log_request_metrics(metrics)
            return UnifiedQueryResponse(
                query=request.query,
                answer=security_validator.SAFE_REFUSAL_MESSAGE,
                route_decision=decision,
                sources=[]
            )

        # Check deterministic arithmetic first before RAG or LLM generation
        arithmetic_val = evaluate_arithmetic(request.query)
        if arithmetic_val is not None:
            answer = format_arithmetic_result(arithmetic_val)
            total_latency = (time.perf_counter() - t_start) * 1000
            decision = RouteDecision(
                route=RouteType.DIRECT,
                confidence=1.0,
                reason="Deterministic arithmetic calculation"
            )
            metrics = RequestMetrics(
                request_id=request_id,
                route=decision.route.value,
                model="calculator",
                retrieved_chunks=0,
                selected_chunks=0,
                context_size_chars=0,
                estimated_input_tokens=estimate_tokens(request.query),
                estimated_output_tokens=estimate_tokens(answer),
                total_estimated_tokens=estimate_tokens(request.query) + estimate_tokens(answer),
                retrieval_latency_ms=0.0,
                generation_latency_ms=0.0,
                total_latency_ms=total_latency,
                cache_hit=False
            )
            log_request_metrics(metrics)

            response = UnifiedQueryResponse(
                query=request.query,
                answer=answer,
                route_decision=decision,
                sources=[]
            )
            cache_service.set(cache_key, response, doc_id=effective_doc_id)
            return response

        decision = query_router.route_query(request.query, doc_id=effective_doc_id)
        
        if decision.route == RouteType.DIRECT:
            # Direct generation without retrieval
            system_prompt = "You are a helpful, general-purpose AI assistant."
            user_prompt = request.query
            
            t_gen_start = time.perf_counter()
            answer = await asyncio.to_thread(llm_service.generate, system_prompt=system_prompt, user_prompt=user_prompt)
            t_gen_end = time.perf_counter()
            
            gen_latency = (t_gen_end - t_gen_start) * 1000
            total_latency = (time.perf_counter() - t_start) * 1000
            
            est_input = estimate_tokens(system_prompt + user_prompt)
            est_output = estimate_tokens(answer)
            
            metrics = RequestMetrics(
                request_id=request_id,
                route=decision.route.value,
                model=settings.LLM_MODEL,
                retrieved_chunks=0,
                selected_chunks=0,
                context_size_chars=0,
                estimated_input_tokens=est_input,
                estimated_output_tokens=est_output,
                total_estimated_tokens=est_input + est_output,
                retrieval_latency_ms=0.0,
                generation_latency_ms=gen_latency,
                total_latency_ms=total_latency,
                cache_hit=False
            )
            log_request_metrics(metrics)
            
            response = UnifiedQueryResponse(
                query=request.query,
                answer=answer,
                route_decision=decision,
                sources=[]
            )
            cache_service.set(cache_key, response, doc_id=effective_doc_id)
            return response
        else:
            # Document retrieval (RAG)
            trace_context.set({})
            filters = {}
            if request.filter_conditions:
                filters.update(request.filter_conditions)
            if effective_doc_id:
                filters["doc_id"] = effective_doc_id

            answer, sources = await asyncio.to_thread(
                rag_service.query,
                question=request.query,
                top_k=request.top_k,
                filter_conditions=filters if filters else None,
                session_id=request.session_id
            )
            internal_metrics = trace_context.get()
            
            total_latency = (time.perf_counter() - t_start) * 1000
            
            est_input = estimate_tokens(internal_metrics.get("system_prompt", "") + internal_metrics.get("user_prompt", ""))
            est_output = estimate_tokens(answer)
            
            metrics = RequestMetrics(
                request_id=request_id,
                route=decision.route.value,
                model=settings.LLM_MODEL,
                retrieved_chunks=internal_metrics.get("retrieved_chunks", 0),
                selected_chunks=internal_metrics.get("selected_chunks", len(sources)),
                context_size_chars=internal_metrics.get("context_size_chars", 0),
                estimated_input_tokens=est_input,
                estimated_output_tokens=est_output,
                total_estimated_tokens=est_input + est_output,
                retrieval_latency_ms=internal_metrics.get("retrieval_latency_ms", 0.0),
                generation_latency_ms=internal_metrics.get("generation_latency_ms", 0.0),
                total_latency_ms=total_latency,
                cache_hit=False
            )
            log_request_metrics(metrics)
            
            response = UnifiedQueryResponse(
                query=request.query,
                answer=answer,
                route_decision=decision,
                sources=[RAGSource(**s) for s in sources]
            )
            if not internal_metrics.get("security_violation"):
                cache_service.set(cache_key, response, doc_id=effective_doc_id)
            return response

            
    except HTTPException:
        raise
    except Exception as e:
        if "Failed to communicate with local LLM" in str(e):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(e)
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during query processing: {str(e)}"
        )
