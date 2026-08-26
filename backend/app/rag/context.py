from typing import List, Dict, Any, Tuple

class ContextAssembler:
    """
    Deduplicates, budgets, and formats retrieved chunks into structured LLM context and citations.
    """
    def __init__(self, max_context_chars: int = 6000):
        self.max_context_chars = max_context_chars

    def assemble(
        self,
        chunks: List[Dict[str, Any]]
    ) -> Tuple[str, List[Dict[str, Any]]]:
        if not chunks:
            return "", []

        context_parts = []
        sources = []
        total_chars = 0
        seen_chunks = set()
        seen_texts = set()

        for chunk in chunks:
            raw_text = chunk.get("text", "")
            cleaned_text = raw_text.strip()
            if not cleaned_text or cleaned_text in seen_texts:
                continue
            seen_texts.add(cleaned_text)

            chunk_id = chunk.get("chunk_id")
            source = chunk.get("source", "unknown")
            page_num = chunk.get("page_number", 1)
            chunk_index = chunk.get("chunk_index", 0)
            doc_id = chunk.get("doc_id", "")
            score = chunk.get("score", 1.0)

            unique_key = chunk_id if chunk_id else f"{doc_id}_{source}_{chunk_index}_{cleaned_text[:50]}"
            if unique_key in seen_chunks:
                continue
            seen_chunks.add(unique_key)

            part = f"--- DOCUMENT: {source} (Page {page_num}) ---\n{cleaned_text}"
            part_len = len(part)


            if total_chars + part_len > self.max_context_chars:
                if not context_parts:
                    # If first chunk exceeds budget, truncate it to fit
                    truncated_text = cleaned_text[: max(100, self.max_context_chars - 100)]
                    context_parts.append(f"[Source: {source}, Page: {page_num}]\n{truncated_text}")
                    sources.append({
                        "source": source,
                        "page_number": page_num,
                        "chunk_index": chunk_index,
                        "doc_id": doc_id,
                        "chunk_id": chunk_id,
                        "score": score,
                        "document_type": chunk.get("document_type", "unknown")
                    })
                break


            context_parts.append(part)
            total_chars += part_len
            sources.append({
                "source": source,
                "page_number": page_num,
                "chunk_index": chunk_index,
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "score": score,
                "document_type": chunk.get("document_type", "unknown")
            })

        context_str = "\n\n".join(context_parts)
        return context_str, sources
