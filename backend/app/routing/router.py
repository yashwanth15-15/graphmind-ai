import re
from backend.app.routing.models import RouteType, RouteDecision

class QueryRouter:
    def __init__(self):
        # Keywords that strongly indicate the user wants information from uploaded documents
        self.document_keywords = [
            r"\bdocument\b", r"\buploaded\b", r"\bpdf\b", r"\bfile\b", 
            r"\btext\b", r"\bchapter\b", r"\bpage\b", r"\bmention\b", 
            r"\bsay about\b", r"\baccording to\b", r"\bcontext\b"
        ]
        self.doc_pattern = re.compile("|".join(self.document_keywords), re.IGNORECASE)
        
        # Keywords that strongly indicate direct questions (math, general coding, greeting)
        self.direct_keywords = [
            r"\bhello\b", r"\bhi\b", r"\bwhat is \d+", r"\bwrite a (python|javascript|java|c\+\+|function|script)\b",
            r"\bexplain (recursion|polymorphism|inheritance)\b", r"\bhow to code\b"
        ]
        self.direct_pattern = re.compile("|".join(self.direct_keywords), re.IGNORECASE)

    def route_query(self, query: str) -> RouteDecision:
        query_clean = query.strip()
        
        if not query_clean:
            raise ValueError("Query cannot be empty")
            
        # Check for explicit direct requests first (precedence over document)
        # e.g., "write a python function to parse a document" is DIRECT
        if self.direct_pattern.search(query_clean):
            return RouteDecision(
                route=RouteType.DIRECT,
                confidence=0.8,
                reason="Query contains explicit direct or general-knowledge keywords"
            )
            
        # Check for explicit document requests
        if self.doc_pattern.search(query_clean):
            return RouteDecision(
                route=RouteType.DOCUMENT,
                confidence=0.9,
                reason="Query contains explicit document-related keywords"
            )
            
        # Ambiguous queries default to DOCUMENT to be safe
        return RouteDecision(
            route=RouteType.DOCUMENT,
            confidence=0.5,
            reason="Query is ambiguous; defaulting to document retrieval for safety"
        )
