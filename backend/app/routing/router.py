from typing import Optional
from backend.app.routing.models import RouteType, RouteDecision, QueryIntent, RetrievalStrategy
from backend.app.routing.intent import IntentClassifier

class QueryRouter:
    def __init__(self):
        self.classifier = IntentClassifier()

    def route_query(self, query: str, doc_id: Optional[str] = None) -> RouteDecision:
        query_clean = (query or "").strip()
        if not query_clean:
            raise ValueError("Query cannot be empty")

        parsed = self.classifier.classify(query_clean, doc_id=doc_id)

        if parsed.intent == QueryIntent.DIRECT_ARITHMETIC:
            return RouteDecision(
                route=RouteType.DIRECT,
                confidence=0.8,
                reason="Query contains explicit direct arithmetic expression",
                intent=parsed.intent,
                retrieval_strategy=parsed.retrieval_strategy,
                parsed_intent=parsed,
            )

        if parsed.intent == QueryIntent.DIRECT_GENERAL or not parsed.requires_retrieval:
            return RouteDecision(
                route=RouteType.DIRECT,
                confidence=parsed.confidence,
                reason="Query is general knowledge or conversational (Direct AI)",
                intent=parsed.intent,
                retrieval_strategy=parsed.retrieval_strategy,
                parsed_intent=parsed,
            )

        if parsed.intent in (
            QueryIntent.DOCUMENT_SUMMARY,
            QueryIntent.DOCUMENT_EXPLANATION,
            QueryIntent.DOCUMENT_COMPARISON,
            QueryIntent.DOCUMENT_EXTRACTION,
            QueryIntent.MULTI_DOCUMENT_SYNTHESIS,
            QueryIntent.MULTI_HOP_DEPENDENCY,
        ):
            return RouteDecision(
                route=RouteType.DOCUMENT,
                confidence=0.9,
                reason=f"Query contains explicit document-related keywords ({parsed.intent.value})",
                intent=parsed.intent,
                retrieval_strategy=parsed.retrieval_strategy,
                parsed_intent=parsed,
            )


        if parsed.confidence >= 0.8:
            return RouteDecision(
                route=RouteType.DOCUMENT,
                confidence=0.9,
                reason="Query contains explicit document-related keywords",
                intent=parsed.intent,
                retrieval_strategy=parsed.retrieval_strategy,
                parsed_intent=parsed,
            )

        # Ambiguous queries default to DOCUMENT to be safe
        return RouteDecision(
            route=RouteType.DOCUMENT,
            confidence=0.5,
            reason="Query is ambiguous; defaulting to document retrieval for safety",
            intent=parsed.intent,
            retrieval_strategy=parsed.retrieval_strategy,
            parsed_intent=parsed,
        )
