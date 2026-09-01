import pytest
from backend.app.routing.intent import IntentClassifier
from backend.app.routing.models import QueryIntent, RetrievalStrategy, RouteType
from backend.app.routing.router import QueryRouter
from backend.app.rag.context import ContextAssembler

# ---------------------------------------------------------
# Intent Classification Tests Across Semantic Variations
# ---------------------------------------------------------

@pytest.fixture
def classifier():
    return IntentClassifier()

@pytest.fixture
def router():
    return QueryRouter()

# Summary Variations
@pytest.mark.parametrize("query", [
    "summarize this",
    "summarise this",
    "give me the gist",
    "give me an overview",
    "what are the key takeaways?",
    "tell me the main points",
    "what should I know from this?",
    "give me a summary of the uploaded document",
    "recap the document",
])
def test_summary_variations(classifier, query):
    parsed = classifier.classify(query, doc_id="doc_1")
    assert parsed.intent == QueryIntent.DOCUMENT_SUMMARY
    assert parsed.retrieval_strategy == RetrievalStrategy.SINGLE_DOC_CHUNKS
    assert parsed.scope == "doc_1"

# Explanation Variations
@pytest.mark.parametrize("query", [
    "explain this",
    "explain this document",
    "describe this",
    "tell me about this",
    "break this down",
    "help me understand this",
    "walk me through this",
])
def test_explanation_variations(classifier, query):
    parsed = classifier.classify(query, doc_id="doc_1")
    assert parsed.intent == QueryIntent.DOCUMENT_EXPLANATION
    assert parsed.retrieval_strategy == RetrievalStrategy.SINGLE_DOC_CHUNKS

# Extraction Variations
@pytest.mark.parametrize("query", [
    "list the technologies",
    "show the technologies",
    "extract the technologies",
    "what technologies are mentioned?",
    "identify the programming languages",
])
def test_extraction_variations(classifier, query):
    parsed = classifier.classify(query)
    assert parsed.intent == QueryIntent.DOCUMENT_EXTRACTION
    assert parsed.retrieval_strategy == RetrievalStrategy.VECTOR_SEARCH

# Comparison Variations
@pytest.mark.parametrize("query", [
    "compare these",
    "compare the documents",
    "contrast these",
    "what are the differences?",
    "what do they have in common?",
    "how are these different?",
])
def test_comparison_variations(classifier, query):
    parsed = classifier.classify(query)
    assert parsed.intent == QueryIntent.DOCUMENT_COMPARISON
    assert parsed.retrieval_strategy == RetrievalStrategy.MULTI_DOC_AGGREGATE
    assert parsed.scope == "GLOBAL"

# Synthesis Variations
@pytest.mark.parametrize("query", [
    "explain all of them",
    "summarize all documents",
    "what connects these documents?",
    "what information connects the company report and product report?",
    "what information is shared across the documents?",
    "what common themes exist?",
    "how are these documents related?",
])
def test_synthesis_variations(classifier, query):
    parsed = classifier.classify(query)
    assert parsed.intent == QueryIntent.MULTI_DOCUMENT_SYNTHESIS
    assert parsed.retrieval_strategy == RetrievalStrategy.MULTI_DOC_AGGREGATE

# Follow-Up Variations
@pytest.mark.parametrize("query", [
    "tell me more",
    "explain that",
    "what about this?",
    "why?",
    "go deeper",
    "elaborate",
    "what about the previous point?",
])
def test_followup_variations(classifier, query):
    parsed = classifier.classify(query)
    assert parsed.intent == QueryIntent.FOLLOW_UP
    assert parsed.requires_retrieval is True

# Direct Variations
@pytest.mark.parametrize("query", [
    "90 * 2",
    "20 - 2",
    "100 / 4",
    "(20 + 5) * 2",
])
def test_direct_arithmetic_variations(classifier, query):
    parsed = classifier.classify(query)
    assert parsed.intent == QueryIntent.DIRECT_ARITHMETIC
    assert parsed.requires_retrieval is False
    assert parsed.retrieval_strategy == RetrievalStrategy.NONE

@pytest.mark.parametrize("query", [
    "What is the capital of France?",
    "hello",
    "tell me a joke",
    "write a python function to add two numbers",
    "What is Python?",
    "What is .NET?",
    "what is .net ?",
    ".net ?",
    "What is machine learning?",
    "microsoft means",
])
def test_direct_general_variations(classifier, query):
    parsed = classifier.classify(query)
    assert parsed.intent == QueryIntent.DIRECT_GENERAL
    assert parsed.requires_retrieval is False
    assert parsed.retrieval_strategy == RetrievalStrategy.NONE

@pytest.mark.parametrize("query", [
    "What does the document say about Python?",
    "Is .NET mentioned in the documents?",
    "Is Python mentioned?",
    "What Python technologies are mentioned?",
    "What Python technologies are in these documents?",
    "What is Yashwanth's CGPA?",
    "What is Yashwanth's salary?",
    "what is graph mind",
    "what is robolift",
    "what is acme robotics",
])
def test_document_grounded_factual_variations(classifier, query):
    parsed = classifier.classify(query)
    # Both DOCUMENT_FACTUAL and NEGATIVE_QUESTION are valid for grounded-retrieval
    # queries — existence/mention queries ("Is X mentioned?") are now correctly
    # detected as NEGATIVE_QUESTION while still requiring document retrieval.
    assert parsed.intent in (
        QueryIntent.DOCUMENT_FACTUAL,
        QueryIntent.DOCUMENT_EXTRACTION,
        QueryIntent.DOCUMENT_EXPLANATION,
        QueryIntent.NEGATIVE_QUESTION,
    )
    assert parsed.requires_retrieval is True
    assert parsed.retrieval_strategy in (RetrievalStrategy.VECTOR_SEARCH, RetrievalStrategy.MULTI_DOC_AGGREGATE)

# ---------------------------------------------------------
# Scope Authority Tests
# ---------------------------------------------------------

def test_scope_authority_is_preserved(classifier):
    # When doc_id is provided, scope is preserved and strategy becomes SINGLE_DOC_CHUNKS
    parsed = classifier.classify("give me the gist", doc_id="company_report")
    assert parsed.scope == "company_report"
    assert parsed.retrieval_strategy == RetrievalStrategy.SINGLE_DOC_CHUNKS

    # When scope is GLOBAL, strategy is MULTI_DOC_AGGREGATE
    parsed_global = classifier.classify("give me the gist", doc_id=None)
    assert parsed_global.scope == "GLOBAL"
    assert parsed_global.retrieval_strategy == RetrievalStrategy.MULTI_DOC_AGGREGATE

# ---------------------------------------------------------
# Context Assembler & Budgeting Tests
# ---------------------------------------------------------

def test_context_assembler_deduplication():
    assembler = ContextAssembler(max_context_chars=1000)
    chunks = [
        {"chunk_id": "c1", "source": "doc1.txt", "text": "Unique chunk 1", "score": 0.9, "page_number": 1},
        {"chunk_id": "c1", "source": "doc1.txt", "text": "Unique chunk 1", "score": 0.9, "page_number": 1}, # duplicate
        {"chunk_id": "c2", "source": "doc2.txt", "text": "Unique chunk 2", "score": 0.8, "page_number": 1},
    ]
    context_str, sources = assembler.assemble(chunks)
    assert len(sources) == 2
    assert "Unique chunk 1" in context_str
    assert "Unique chunk 2" in context_str

def test_context_assembler_budget_limit():
    assembler = ContextAssembler(max_context_chars=120)
    chunks = [
        {"chunk_id": "c1", "source": "doc1.txt", "text": "A" * 50, "score": 0.9, "page_number": 1},
        {"chunk_id": "c2", "source": "doc2.txt", "text": "B" * 50, "score": 0.8, "page_number": 1},
        {"chunk_id": "c3", "source": "doc3.txt", "text": "C" * 50, "score": 0.7, "page_number": 1},
    ]
    context_str, sources = assembler.assemble(chunks)
    assert len(sources) <= 2
    assert len(context_str) <= 120
