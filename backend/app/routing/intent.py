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

# Conversational & Direct Fast-Path Commands
CONVERSATIONAL_COMMAND_PATTERNS = [
    r"\b(write|create|generate)\s+a\s+(python|javascript|java|c\+\+|function|script|sql|code|poem|story)\b",
    r"\bhow\s+to\s+(code|program|install|run|learn)\b",
    r"\bwho\s+(are\s+you|created\s+you)\b",
    r"\bwhat\s+(can\s+you\s+do|are\s+you)\b",
    r"\btell\s+me\s+a\s+(joke|riddle|story)\b",
    r"^(hello|hi|hey|greetings|good\s+(morning|afternoon|evening))\b",
]
CONVERSATIONAL_COMMAND_REGEX = re.compile("|".join(CONVERSATIONAL_COMMAND_PATTERNS), re.IGNORECASE)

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
    r"\bwhat\s+(technologies|tools|programming\s+languages|languages|subjects|features)\s+(are\s+mentioned|do\s+students|are\s+used|are\s+in\s+(these|the)\s+documents?)\b",
    r"\bwhich\s+((programming\s+)?languages|technologies|tools|skills|subjects|features)\s+(are\s+mentioned|are\s+used|are\s+in\s+(these|the)\s+documents?)\b",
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
    r"\bwhat\s+is\s+(this|the|the\s+uploaded)\s*(document|pdf|file|text)?\s+about\b",
    r"\bwhat\s+does\s+(this|the|the\s+uploaded)\s*(document|pdf|file|text)\s+say\b",
    r"\bwhat\s+information\s+is\s+(contained|in\s+(this|the|the\s+uploaded))\b",
    r"^what\s+is\s+this\??$",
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

# Follow-up patterns
FOLLOW_UP_PATTERNS = [
    r"^(tell me more|explain that|what about this\??|why\??|go deeper|elaborate|what about the previous point\??)$",
    r"\b(tell me more about that|expand on that|can you elaborate|what else\??)\b",
    r"^(which one|how so\??|what about that\??)$",
]
FOLLOW_UP_REGEX = re.compile("|".join(FOLLOW_UP_PATTERNS), re.IGNORECASE)

# Explicit Document / Context Cues
DOCUMENT_CUES = [
    r"\bdocuments?\b", r"\bupload(ed|s)?\b", r"\bpdfs?\b", r"\bfiles?\b",
    r"\breports?\b", r"\btexts?\b", r"\bchapters?\b", r"\bpages?\b",
    r"\bmention(ed|s|ing)?\b", r"\bsays?\s+about\b", r"\baccording\s+to\b",
    r"\bcontext\b", r"\bin\s+this\b", r"\bin\s+these\b", r"\bfrom\s+this\b",
    r"\bfrom\s+these\b", r"\bin\s+the\s+(document|file|report|pdf|text)\b",
    r"\bauthor\b", r"\bresume\b"
]
DOCUMENT_CUE_REGEX = re.compile("|".join(DOCUMENT_CUES), re.IGNORECASE)

# Known Custom Entities in Indexed Documents
CUSTOM_ENTITIES = [
    r"\bgraph\s*mind\b", r"\brobo\s*lift\b", r"\bacme\s*(robotics)?\b",
    r"\byashwanth\b", r"\bbankapalli\b", r"\bnagarjuna\s*(institute)?\b",
    r"\bvisakhapatnam\b", r"\bcompany_report\b", r"\bproduct_report\b",
    r"\bclimate_report\b", r"\buniversity_report\b"
]
CUSTOM_ENTITY_REGEX = re.compile("|".join(CUSTOM_ENTITIES), re.IGNORECASE)

# Possessive attribute patterns e.g. "Yashwanth's CGPA", "company's revenue", "the robot's battery"
POSSESSIVE_REGEX = re.compile(r"\b[A-Za-z0-9_]+('s|s')\b", re.IGNORECASE)

# General Knowledge / Definitional Patterns (Direct AI)
GENERAL_KNOWLEDGE_PATTERNS = [
    r"^(what\s+is|what\s+are|what's|define|explain|describe|who\s+is|who\s+was|meaning\s+of|definition\s+of)\s+([a-zA-Z0-9_\-\.\+\#\s]+)\??$",
    r"^([a-zA-Z0-9_\-\.\+\#]{1,20})\s*\?+$",
    r"^([a-zA-Z0-9_\-\.\+\#\s]{1,30})\s+(means|definition|meaning)\??$",
    r"\bcapital\s+of\b",
    r"\bwho\s+(is|was)\s+(albert\s+einstein|alan\s+turing|isaac\s+newton|charles\s+darwin|galileo|aristotle|plato|socrates|elon\s+musk|bill\s+gates|steve\s+jobs)\b",
]
GENERAL_KNOWLEDGE_REGEX = re.compile("|".join(GENERAL_KNOWLEDGE_PATTERNS), re.IGNORECASE)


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
        # Layer 1: Deterministic Fast-Path (Arithmetic & Conversational Commands)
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

        if CONVERSATIONAL_COMMAND_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.DIRECT_GENERAL,
                scope=scope,
                requires_retrieval=False,
                retrieval_strategy=RetrievalStrategy.NONE,
                confidence=0.9,
                normalized_query=query_clean,
                original_query=query_clean,
            )

        # -------------------------------------------------------------------
        # Layer 2: Explicit Document Scope Given
        # -------------------------------------------------------------------
        if doc_id:
            if SUMMARY_REGEX.search(query_clean):
                return ParsedQueryIntent(
                    intent=QueryIntent.DOCUMENT_SUMMARY,
                    scope=scope,
                    requires_retrieval=True,
                    retrieval_strategy=RetrievalStrategy.SINGLE_DOC_CHUNKS,
                    confidence=0.95,
                    normalized_query="document summary overview key takeaways",
                    original_query=query_clean,
                )
            if EXPLANATION_REGEX.search(query_clean):
                return ParsedQueryIntent(
                    intent=QueryIntent.DOCUMENT_EXPLANATION,
                    scope=scope,
                    requires_retrieval=True,
                    retrieval_strategy=RetrievalStrategy.SINGLE_DOC_CHUNKS,
                    confidence=0.95,
                    normalized_query="explanation document overview description",
                    original_query=query_clean,
                )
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
        # Layer 3: Multi-Document Synthesis / Comparison / Extraction
        # -------------------------------------------------------------------
        if SYNTHESIS_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.MULTI_DOCUMENT_SYNTHESIS,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=RetrievalStrategy.MULTI_DOC_AGGREGATE,
                confidence=0.9,
                normalized_query="cross-document relationships shared themes connections",
                original_query=query_clean,
            )

        if COMPARISON_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.DOCUMENT_COMPARISON,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=RetrievalStrategy.MULTI_DOC_AGGREGATE,
                confidence=0.9,
                normalized_query="comparison differences similarities breakdown",
                original_query=query_clean,
            )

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

        if SUMMARY_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.DOCUMENT_SUMMARY,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=RetrievalStrategy.MULTI_DOC_AGGREGATE,
                confidence=0.9,
                normalized_query="document summary overview key takeaways",
                original_query=query_clean,
            )

        if EXPLANATION_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.DOCUMENT_EXPLANATION,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=RetrievalStrategy.MULTI_DOC_AGGREGATE,
                confidence=0.9,
                normalized_query="explanation document overview description",
                original_query=query_clean,
            )

        if FOLLOW_UP_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.FOLLOW_UP,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=RetrievalStrategy.VECTOR_SEARCH,
                confidence=0.8,
                normalized_query=query_clean,
                original_query=query_clean,
            )

        # -------------------------------------------------------------------
        # Layer 4: Explicit Document Cues, Possessives & Custom Indexed Entities
        # -------------------------------------------------------------------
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

        if POSSESSIVE_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.DOCUMENT_FACTUAL,
                scope=scope,
                requires_retrieval=True,
                retrieval_strategy=RetrievalStrategy.VECTOR_SEARCH,
                confidence=0.9,
                normalized_query=query_clean,
                original_query=query_clean,
            )

        if CUSTOM_ENTITY_REGEX.search(query_clean):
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
        # Layer 5: General Knowledge & Conversational -> Direct AI
        # -------------------------------------------------------------------
        if GENERAL_KNOWLEDGE_REGEX.search(query_clean):
            return ParsedQueryIntent(
                intent=QueryIntent.DIRECT_GENERAL,
                scope=scope,
                requires_retrieval=False,
                retrieval_strategy=RetrievalStrategy.NONE,
                confidence=0.85,
                normalized_query=query_clean,
                original_query=query_clean,
            )

        # -------------------------------------------------------------------
        # Layer 6: Safe Ambiguous Default
        # -------------------------------------------------------------------
        return ParsedQueryIntent(
            intent=QueryIntent.DOCUMENT_FACTUAL,
            scope=scope,
            requires_retrieval=True,
            retrieval_strategy=RetrievalStrategy.VECTOR_SEARCH,
            confidence=0.5,
            normalized_query=query_clean,
            original_query=query_clean,
        )
