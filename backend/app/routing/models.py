from enum import Enum
from typing import Optional, List
from pydantic import BaseModel, Field

class RouteType(str, Enum):
    DIRECT = "DIRECT"
    DOCUMENT = "DOCUMENT"

class QueryIntent(str, Enum):
    DIRECT_ARITHMETIC = "DIRECT_ARITHMETIC"
    DIRECT_GENERAL = "DIRECT_GENERAL"
    DOCUMENT_FACTUAL = "DOCUMENT_FACTUAL"
    NEGATIVE_QUESTION = "NEGATIVE_QUESTION"
    DOCUMENT_SUMMARY = "DOCUMENT_SUMMARY"
    DOCUMENT_EXPLANATION = "DOCUMENT_EXPLANATION"
    DOCUMENT_EXTRACTION = "DOCUMENT_EXTRACTION"
    DOCUMENT_COMPARISON = "DOCUMENT_COMPARISON"
    DOCUMENT_ANALYSIS = "DOCUMENT_ANALYSIS"
    MULTI_DOCUMENT_SYNTHESIS = "MULTI_DOCUMENT_SYNTHESIS"
    MULTI_HOP_DEPENDENCY = "MULTI_HOP_DEPENDENCY"
    FOLLOW_UP = "FOLLOW_UP"

class RetrievalStrategy(str, Enum):
    NONE = "NONE"
    VECTOR_SEARCH = "VECTOR_SEARCH"
    SINGLE_DOC_CHUNKS = "SINGLE_DOC_CHUNKS"
    MULTI_DOC_AGGREGATE = "MULTI_DOC_AGGREGATE"

class ParsedQueryIntent(BaseModel):
    intent: QueryIntent
    scope: str = "GLOBAL"
    requires_retrieval: bool = True
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.VECTOR_SEARCH
    confidence: float = 1.0
    referenced_document_ids: List[str] = []
    normalized_query: str = ""
    original_query: str = ""

class RouteDecision(BaseModel):
    route: RouteType
    confidence: float
    reason: str
    intent: Optional[QueryIntent] = None
    retrieval_strategy: Optional[RetrievalStrategy] = None
    parsed_intent: Optional[ParsedQueryIntent] = None
