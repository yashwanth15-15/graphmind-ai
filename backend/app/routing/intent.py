import re
from typing import Optional, List, Dict, Any, Tuple
from backend.app.routing.models import (
    RouteType,
    QueryIntent,
    RetrievalStrategy,
    ParsedQueryIntent,
    RouteDecision,
)
from backend.app.routing.arithmetic import is_arithmetic

# ---------------------------------------------------------------------------
# Compiled Semantic Patterns for Intent Detection
# ---------------------------------------------------------------------------

# Direct conversational & general knowledge
DIRECT_PATTERNS = [
    r"\bhello\b", r"\bhi\b", r"\bhey\b", r"\bgreetings\b",
    r"\bwrite a (python|javascript|java|c\+\+|function|script|sql|code)\b",
    r"\bexplain (recursion|polymorphism|inheritance|async|await|pointers|closures)\b",
    r"\bhow to code\b",
    r"\bcapital of\b",
    r"\bwhat is the capital of\b",
    r"\bwhat is the (meaning|definition) of\b",
    r"\btell me a (joke|riddle|story)\b",
    r"\bwho are you\b", r"\bwhat are you\b", r"\bwhat can you do\b",
]
DIRECT_REGEX = re.compile("|".join(DIRECT_PATTERNS), re.IGNORECASE)

# Follow-up patterns
FOLLOW_UP_PATTERNS = [
    r"^(tell me more|explain that|what about this\??|why\??|go deeper|elaborate|what about the previous point\??)$",
    r"\b(tell me more about that|expand on that|can you elaborate|what else\??)\b",
    r"^(which one|how so\??|what about that\??)$",
]
FOLLOW_UP_REGEX = re.compile("|".join(FOLLOW_UP_PATTERNS), re.IGNORECASE)

# Multi-Document Synthesis / Cross-Document Connection patterns
SYNTHESIS_PATTERNS = [
    r"\bwhat\s+(information\s+)?(connect|relate|link)(s|ed|ing)?\b",
    r"\bwhat\s+is\s+the\s+relationship\b",
    r"\brelationship(s)?\b",
    r"\b(shared\s+information|information\s+is\s+shared)\b",
    r"\bshare(d|s)?\s+(across|between|among)\b",
    r"\bcommon\s+(themes?|elements?|aspects?|points?|topics?)\b",
    r"\bhow\s+(do|are|does).{0,30}(relat(e|ed|ing)|connect(ed|ing)?|link(ed|ing)?)\b",
    r"\bexplain\s+(all\s+of\s+them|all\s+documents|every\s+document)\b",
    r"\bsummarize\s+all\s+(four\s+)?documents\b",
    r"\bsummarise\s+all\s+(four\s+)?documents\b",
    r"\bconnect(s|ed|ing)?\s+the\s+(documents|reports)\b",
]
SYNTHESIS_REGEX = re.compile("|".join(SYNTHESIS_PATTERNS), re.IGNORECASE)

# Comparison patterns
COMPARISON_PATTERNS = [
    r"\bcompar(e|ing|ison)\b",
    r"\bcontrast(ing)?\b",
    r"\bdiffer(ence|ences|ent)\b",
    r"\bwhat\s+do.{0,30}have\s+in\s+common\b",
    r"\bhow\s+are\s+(these|they|the\s+documents)\s+different\b",
    r"\bcompare\s+.{1,40}\s+with\s+.{1,40}\b",
]
COMPARISON_REGEX = re.compile("|".join(COMPARISON_PATTERNS), re.IGNORECASE)

# Extraction patterns
EXTRACTION_PATTERNS = [
    r"\b(list|show|extract|identify|enumerate|name)\s+(the\s+|all\s+)?((programming\s+)?languages|technologies|tools|skills|entities|names|dates|numbers|features|subjects|programs)\b",
    r"\bwhat\s+(technologies|tools|programming\s+languages|languages|subjects|features)\s+(are\s+mentioned|do\s+students|are\s+used)\b",
]
EXTRACTION_REGEX = re.compile("|".join(EXTRACTION_PATTERNS), re.IGNORECASE)


# Explanation patterns
EXPLANATION_PATTERNS = [
    r"\bexplain\s+(this|the|the\s+uploaded)\s*(document|pdf|file|text|paper|report)?\b",
    r"\bdescribe\s+(this|the|the\s+uploaded)\s*(document|pdf|file|text|paper|report)?\b",
    r"\btell\s+me\s+about\s+(this|the|the\s+uploaded)\s*(document|pdf|file|text)?\b",
    r"\bbreak\s+(this|it)\s+down\b",
    r"\bhelp\s+me\s+understand\s+(this|it)\b",
    r"\bwalk\s+me\s+through\s+(this|it)\b",
    r"\bwhat\s+is\s+(this|the|the\s+uploaded)\s*(document|pdf|file|text)\s+about\b",
    r"\bwhat\s+does\s+(this|the|the\s+uploaded)\s*(document|pdf|file|text)\s+say\b",
    r"\bwhat\s+information\s+is\s+(contained|in\s+(this|the|the\s+uploaded))\b",
]
EXPLANATION_REGEX = re.compile("|".join(EXPLANATION_PATTERNS), re.IGNORECASE)


# Summarization patterns
SUMMARY_PATTERNS = [
    r"\bsummari[zs](e|ation|ing|es)?\b",
    r"\bsummary\b",
    r"\bsum\s+up\b",
    r"\bgist\b",
    r"\bkey\s+(points?|takeaways?|ideas?|highlights?|findings?)\b",
    r"\bmain\s+(points?|takeaways?|ideas?|highlights?|findings?)\b",
    r"\boverview(\s+of\s+(this|the|the\s+uploaded)\s+(document|pdf|file|text|paper|report|upload|documents))?\b",
    r"\bwhat\s+should\s+I\s+know\s+from\s+this\b",
    r"\btell\s+me\s+the\s+main\s+points\b",
    r"\b(synopsis|digest|recap|rundown|abstract)\b",
]
SUMMARY_REGEX = re.compile("|".join(SUMMARY_PATTERNS), re.IGNORECASE)

# Document keyword cues
DOCUMENT_CUES = [
    r"\bdocument\b", r"\buploaded\b", r"\bpdf\b", r"\bfile\b",
    r"\btext\b", r"\bchapter\b", r"\bpage\b", r"\bmention\b",
    r"\bsay about\b", r"\baccording to\b", r"\bcontext\b"
]
DOCUMENT_CUE_REGEX = re.compile("|".join(DOCUMENT_CUES), re.IGNORECASE)


class IntentClassifier:
    """
    Modular, layered Query Understanding component.
    Classifies user queries into structured intents with associated retrieval strategies and normalized queries.
    """

    def classify(self, query: str, doc_id: Optional[str] = None) -> ParsedQueryIntent:
        query_clean = (query or "").strip()
        scope = doc_id if doc_id else "GLOBAL"

        if not query_clean:
            raise ValueError("Query cannot be empty")

        # -------------------------------------------------------------------
        # Layer 1: Deterministic Fast-Path
        # -------------------------------------------------------------------
        if is_arithmetic(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.DIRECT_ARITHMETIC,
                scope=scope,
                requires_retrieval=False,
                retrieval_strategy=RetrievalStrategy.NONE,
                confidence=1.0,
                normalized_query=query_clean,
                original_query=query_clean,
            )

        if DIRECT_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.DIRECT_GENERAL,
                scope=scope,
                requires_retrieval=False,
                retrieval_strategy=RetrievalStrategy.NONE,
                confidence=0.85,
                normalized_query=query_clean,
                original_query=query_clean,
            )

        if FOLLOW_UP_REGEX.search(query_clean):
            strategy = RetrievalStrategy.SINGLE_DOC_CHUNKS if doc_id else RetrievalStrategy.VECTOR_SEARCH
            return ParsedQueryIntent(
                intent=QueryIntent.FOLLOW_UP,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=strategy,
                confidence=0.8,
                normalized_query=query_clean,
                original_query=query_clean,
            )

        # -------------------------------------------------------------------
        # Layer 2: Semantic Intent Classification
        # -------------------------------------------------------------------
        # Check Multi-Document Synthesis
        if SYNTHESIS_REGEX.search(query_clean):
            strategy = RetrievalStrategy.SINGLE_DOC_CHUNKS if doc_id else RetrievalStrategy.MULTI_DOC_AGGREGATE
            return ParsedQueryIntent(
                intent=QueryIntent.MULTI_DOCUMENT_SYNTHESIS,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=strategy,
                confidence=0.9,
                normalized_query="cross-document relationships shared themes connections",
                original_query=query_clean,
            )

        # Check Comparison
        if COMPARISON_REGEX.search(query_clean):
            strategy = RetrievalStrategy.SINGLE_DOC_CHUNKS if doc_id else RetrievalStrategy.MULTI_DOC_AGGREGATE
            return ParsedQueryIntent(
                intent=QueryIntent.DOCUMENT_COMPARISON,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=strategy,
                confidence=0.9,
                normalized_query="comparison differences similarities breakdown",
                original_query=query_clean,
            )

        # Check Extraction
        if EXTRACTION_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.DOCUMENT_EXTRACTION,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=RetrievalStrategy.VECTOR_SEARCH,
                confidence=0.85,
                normalized_query=query_clean,
                original_query=query_clean,
            )

        # Check Summary
        if SUMMARY_REGEX.search(query_clean):
            strategy = RetrievalStrategy.SINGLE_DOC_CHUNKS if doc_id else RetrievalStrategy.MULTI_DOC_AGGREGATE
            return ParsedQueryIntent(
                intent=QueryIntent.DOCUMENT_SUMMARY,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=strategy,
                confidence=0.9,
                normalized_query="document summary overview key takeaways",
                original_query=query_clean,
            )

        # Check Explanation
        if EXPLANATION_REGEX.search(query_clean):
            strategy = RetrievalStrategy.SINGLE_DOC_CHUNKS if doc_id else RetrievalStrategy.MULTI_DOC_AGGREGATE
            return ParsedQueryIntent(
                intent=QueryIntent.DOCUMENT_EXPLANATION,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=strategy,
                confidence=0.9,
                normalized_query="explanation document overview description",
                original_query=query_clean,
            )

        # Explicit document keywords -> DOCUMENT_FACTUAL
        if DOCUMENT_CUE_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.DOCUMENT_FACTUAL,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=RetrievalStrategy.VECTOR_SEARCH,
                confidence=0.9,
                normalized_query=query_clean,
                original_query=query_clean,
            )

        # -------------------------------------------------------------------
        # Layer 3: Safe Ambiguous Default
        # -------------------------------------------------------------------
        # Default ambiguous questions to DOCUMENT_FACTUAL for safety
        return ParsedQueryIntent(
            intent=QueryIntent.DOCUMENT_FACTUAL,
            scope=scope,
            requires_retrieval=True,
            retrieval_strategy=RetrievalStrategy.VECTOR_SEARCH,
            confidence=0.6,
            normalized_query=query_clean,
            original_query=query_clean,
        )
