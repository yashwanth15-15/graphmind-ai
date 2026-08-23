import hashlib
from typing import List, Dict, Any, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    def _generate_chunk_id(self, doc_id: str, chunk_index: int, text: str) -> str:
        """Generate a deterministic chunk ID from doc_id, index, and text content hash."""
        text_hash = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
        unique_string = f"{doc_id}_{chunk_index}_{text_hash}"
        return hashlib.md5(unique_string.encode("utf-8")).hexdigest()

    def chunk_document(
        self,
        filename: str,
        document_type: str,
        extracted_pages: List[Dict[str, Any]],
        doc_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Chunks an extracted document into smaller pieces.
        extracted_pages is a list of dicts: {"page_number": int, "text": str, "metadata": dict}
        """
        effective_doc_id = doc_id if doc_id else filename
        chunks = []
        chunk_index = 0

        for page in extracted_pages:
            page_text = page.get("text", "")
            page_number = page.get("page_number", 1)
            page_metadata = page.get("metadata", {})

            if not page_text.strip():
                continue

            split_texts = self.splitter.split_text(page_text)

            for text_chunk in split_texts:
                cleaned_chunk = text_chunk.strip()
                if not cleaned_chunk:
                    continue

                chunk_id = self._generate_chunk_id(effective_doc_id, chunk_index, cleaned_chunk)

                chunks.append({
                    "chunk_id": chunk_id,
                    "doc_id": effective_doc_id,
                    "text": cleaned_chunk,
                    "source": filename,
                    "document_type": document_type,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "metadata": page_metadata
                })
                chunk_index += 1

        return chunks

