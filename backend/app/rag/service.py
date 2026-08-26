import re
import time
from typing import List, Dict, Any, Tuple, Optional
from backend.app.core.config import settings
from backend.app.services.embeddings import LocalEmbeddingService
from backend.app.retrieval.service import RetrievalService
from backend.app.llm.base import LLMService
from backend.app.routing.intent import IntentClassifier, SUMMARY_REGEX, SYNTHESIS_REGEX, COMPARISON_REGEX, EXPLANATION_REGEX
from backend.app.routing.models import QueryIntent, RetrievalStrategy
from backend.app.retrieval.strategy import RetrievalStrategyExecutor
from backend.app.rag.context import ContextAssembler

from backend.app.observability.metrics import trace_context

def is_summarization_query(query: str) -> bool:
    """
    Backwards-compatible helper to detect summarization, comparison, and synthesis intents.
    """
    if not query or not isinstance(query, str):
        return False
    return bool(
        SUMMARY_REGEX.search(query)
        or SYNTHESIS_REGEX.search(query)
        or COMPARISON_REGEX.search(query)
        or EXPLANATION_REGEX.search(query)
    )


def is_refusal_answer(answer: str) -> bool:
    """
    Checks if an answer indicates a complete refusal where the requested information could not be found.
    """
    if not answer or not isinstance(answer, str):
        return True
    lower = answer.strip().lower()

    # Check if the response starts with a refusal phrase
    refusal_starts = [
        "i cannot find the answer",
        "i can't find the answer",
        "cannot find the answer to this question",
        "the provided document does not contain",
        "the provided documents do not contain",
        "the provided context does not contain",
        "the context provided does not contain",
        "no information is provided about",
        "there is no information regarding",
        "there is no information provided about",
        "information is not provided in the",
        "cannot be found in the uploaded documents",
    ]
    if any(lower.startswith(prefix) for prefix in refusal_starts):
        return True

    # Check for short total refusals (e.g. "Yashwanth's salary is not mentioned in the context.")
    if len(lower) < 160 and any(cue in lower for cue in [
        "is not provided",
        "not mentioned in the",
        "cannot be found",
        "no information available",
    ]) and not any(pos in lower for pos in ["located in", "cgpa", "founded in", "uses qdrant", "develops", "features"]):
        return True

    return False


def get_system_prompt_for_intent(intent: QueryIntent) -> str:
    """
    Builds an intent-tailored system prompt to optimize grounded generation and synthesis.
    """
    if intent in (QueryIntent.DOCUMENT_COMPARISON, QueryIntent.MULTI_DOCUMENT_SYNTHESIS):
        return (
            "You are a helpful, evidence-based AI assistant. You answer user questions using only the provided context from retrieved documents.\n\n"
            "INSTRUCTIONS FOR DOCUMENT COMPARISON & SYNTHESIS:\n"
            "1. Provide a direct, constructive, and structured comparative analysis of the documents present in the Context.\n"
            "2. Structure your response clearly:\n"
            "   - Begin directly with a structured breakdown (or markdown table) listing each Document, its Domain, Main Subject/Topic, and Key Information.\n"
            "   - Key Differences: Detail how the documents differ in subject matter, domain, purpose, and scope.\n"
            "   - Notable Relationships / Similarities:\n"
            "     * Identify any shared entities, shared products, shared topics, or shared technologies across the documents.\n"
            "     * When documents share an entity or product (such as a company and its product): Explain that both documents are connected through that shared entity/product, and describe how their scopes differ (for example, one document provides organizational/business context, while the other focuses on technical specifications). In this case, do NOT claim there are no commonalities or no shared subject matter.\n"
            "     * When documents have NO shared entities, products, or topics: State clearly that the documents do not share a strong common subject and that their similarities are structural rather than topical.\n"
            "3. Do NOT make contradictory claims such as 'there is nothing to compare' or 'there are no documents to compare'. Deliver the comparison directly.\n"
            "4. Only if the Context contains zero text or is completely empty, state that the information cannot be found in the uploaded documents.\n"
            "5. Do NOT invent facts not present in the Context."
        )
    elif intent in (QueryIntent.DOCUMENT_SUMMARY, QueryIntent.DOCUMENT_EXPLANATION, QueryIntent.DOCUMENT_ANALYSIS):
        return (
            "You are a helpful, evidence-based AI assistant. You answer user questions using only the provided context from retrieved documents.\n\n"
            "INSTRUCTIONS:\n"
            "1. Provide a comprehensive summary or explanation using the facts present in the Context.\n"
            "2. Break down the key points, topics, and details described in the documents.\n"
            "3. State the answer directly without conversational filler.\n"
            "4. Only if the Context contains no relevant information, state that the information cannot be found in the uploaded documents.\n"
            "5. Do NOT invent facts not present in the Context."
        )
    else:
        return (
            "You are a helpful, evidence-based AI assistant. You answer user questions using only the provided context from retrieved documents.\n\n"
            "INSTRUCTIONS:\n"
            "1. Answer the question directly and factually in 1-2 clear, complete sentences using relevant facts from the Context.\n"
            "2. When asked \"what is [X]\" or about an entity/topic, describe what the Context states about it (such as tools, technologies, operations, or locations used). State those facts directly as the answer rather than stating that a full definition is missing.\n"
            "3. Do NOT include conversational filler, meta-commentary, or phrases like 'as stated in the context' or 'based on the provided text'. State the answer directly.\n"
            "4. If the requested information is absent from the Context, state that the information cannot be found in the uploaded documents.\n"
            "5. Do NOT invent facts not present in the Context."
        )


class RAGService:
    def __init__(
        self,
        embedding_service: LocalEmbeddingService,
        retrieval_service: RetrievalService,
        llm_service: LLMService,
        score_threshold: Optional[float] = None,
        max_context_chars: Optional[int] = None
    ):
        self.embedding_service = embedding_service
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service
        self.score_threshold = score_threshold if score_threshold is not None else settings.SCORE_THRESHOLD
        self.max_context_chars = max_context_chars if max_context_chars is not None else settings.MAX_CONTEXT_CHARS

        self.intent_classifier = IntentClassifier()
        self.strategy_executor = RetrievalStrategyExecutor(
            retrieval_service=self.retrieval_service,
            embedding_service=self.embedding_service,
            score_threshold=self.score_threshold,
            max_context_chars=self.max_context_chars
        )
        self.context_assembler = ContextAssembler(max_context_chars=self.max_context_chars)

    def query(
        self,
        question: str,
        top_k: int = 5,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Processes a RAG query through the modular Query Understanding -> Retrieval Strategy -> Context Assembly -> LLM pipeline.
        """
        t0 = time.perf_counter()
        doc_id = (filter_conditions or {}).get("doc_id")

        # 1. Query Understanding & Retrieval Strategy Selection
        parsed_intent = self.intent_classifier.classify(question, doc_id=doc_id)
        is_summary_like = parsed_intent.intent in (
            QueryIntent.DOCUMENT_SUMMARY,
            QueryIntent.DOCUMENT_EXPLANATION,
            QueryIntent.DOCUMENT_COMPARISON,
            QueryIntent.MULTI_DOCUMENT_SYNTHESIS,
            QueryIntent.DOCUMENT_ANALYSIS,
        )

        # 2. Strategy Execution (RAGService always retrieves if invoked)
        strategy = parsed_intent.retrieval_strategy
        if strategy == RetrievalStrategy.NONE:
            strategy = RetrievalStrategy.VECTOR_SEARCH

        valid_results = self.strategy_executor.execute(
            strategy=strategy,
            query=question,
            top_k=top_k,
            doc_id=doc_id,
            filter_conditions=filter_conditions,
            retrieval_service=self.retrieval_service,
            embedding_service=self.embedding_service,
        )

        # If vector search yielded nothing for a summary-like query, attempt fallback
        if not valid_results and is_summary_like:
            if doc_id:
                valid_results = self.retrieval_service.get_document_chunks(doc_id=doc_id, limit=top_k * 4)
            else:
                docs = self.retrieval_service.list_indexed_documents()
                if docs:
                    chunks_per_doc = max(1, (top_k * 2) // len(docs))
                    all_chunks = []
                    for d in docs:
                        d_chunks = self.retrieval_service.get_document_chunks(doc_id=d["doc_id"], limit=chunks_per_doc)
                        all_chunks.extend(d_chunks)
                    valid_results = all_chunks

        t_retrieval = time.perf_counter()
        retrieval_latency_ms = (t_retrieval - t0) * 1000
        retrieved_count = len(valid_results)

        if not valid_results:
            try:
                ctx = trace_context.get()
                ctx.update({
                    "retrieved_chunks": 0,
                    "selected_chunks": 0,
                    "context_size_chars": 0,
                    "retrieval_latency_ms": retrieval_latency_ms,
                    "generation_latency_ms": 0.0,
                    "system_prompt": "",
                    "user_prompt": ""
                })
            except LookupError:
                pass
            return "I cannot find the answer to this question in the uploaded documents.", []

        # 3. Context Assembly & Budgeting
        context_str, sources = self.context_assembler.assemble(valid_results)

        if not context_str or not sources:
            try:
                ctx = trace_context.get()
                ctx.update({
                    "retrieved_chunks": retrieved_count,
                    "selected_chunks": 0,
                    "context_size_chars": 0,
                    "retrieval_latency_ms": retrieval_latency_ms,
                    "generation_latency_ms": 0.0,
                    "system_prompt": "",
                    "user_prompt": ""
                })
            except LookupError:
                pass
            return "I cannot find the answer to this question in the uploaded documents.", []

        # 4. Evidence-Based Prompt Generation
        system_prompt = get_system_prompt_for_intent(parsed_intent.intent)
        user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}\n\nAnswer:"

        # 5. LLM Call
        t_gen_start = time.perf_counter()
        try:
            answer = self.llm_service.generate(system_prompt=system_prompt, user_prompt=user_prompt)
        except Exception as e:
            raise Exception(f"Failed to communicate with local LLM: {str(e)}")
        t_gen_end = time.perf_counter()
        generation_latency_ms = (t_gen_end - t_gen_start) * 1000

        # Citation Consistency: if answer is a refusal/unsupported fallback, clear sources
        if is_refusal_answer(answer):
            sources = []
            if "cannot find the answer" in answer.lower():
                answer = "I cannot find the answer to this question in the uploaded documents."

        try:
            ctx = trace_context.get()
            ctx.update({
                "retrieved_chunks": retrieved_count,
                "selected_chunks": len(sources),
                "context_size_chars": len(context_str),
                "retrieval_latency_ms": retrieval_latency_ms,
                "generation_latency_ms": generation_latency_ms,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt
            })
        except LookupError:
            pass

        return answer, sources
