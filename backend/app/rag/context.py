import re
from typing import List, Dict, Any, Tuple, Optional


def compress_chunk_text(text: str, max_chars: int) -> str:
    """
    Evidence-aware extractive compression for individual oversized chunks.
    Preserves key sentences and entities within the allocated budget without blind chopping.
    """
    if len(text) <= max_chars:
        return text

    # Split into sentences using punctuation boundaries
    sentences = re.split(r'(?<=[.!?\n])\s+', text)
    if not sentences:
        return text[:max_chars].rstrip() + " [...]"

    compressed_parts = []
    current_len = 0
    target_budget = max(50, max_chars - 10)  # room for ' [...]'

    for sent in sentences:
        sent_clean = sent.strip()
        if not sent_clean:
            continue
        sent_len = len(sent_clean) + (1 if compressed_parts else 0)
        if current_len + sent_len <= target_budget:
            compressed_parts.append(sent_clean)
            current_len += sent_len
        else:
            # If no sentence fit yet, take prefix of first sentence
            if not compressed_parts:
                compressed_parts.append(sent_clean[:target_budget].rstrip())
            break

    result = " ".join(compressed_parts)
    if len(result) < len(text):
        result = result.rstrip() + " [...]"
    return result


class ContextAssembler:
    """
    Deduplicates, budgets, compresses, and formats retrieved chunks into structured LLM context and citations.
    Wraps all external document content in explicit untrusted data boundary tags.
    """
    def __init__(
        self,
        max_context_chars: int = 6000,
        compression_enabled: bool = True,
        compression_max_chunk_chars: int = 1200
    ):
        self.max_context_chars = max_context_chars
        self.compression_enabled = compression_enabled
        self.compression_max_chunk_chars = compression_max_chunk_chars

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

        num_chunks = len(chunks)
        # Compute dynamic per-chunk budget to prevent huge single chunks from starving secondary documents
        if self.compression_enabled and num_chunks > 1:
            per_chunk_target = max(600, self.max_context_chars // min(num_chunks, 4))
            effective_max_chunk = min(self.compression_max_chunk_chars, per_chunk_target)
        else:
            effective_max_chunk = self.max_context_chars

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

            # Apply evidence-aware compression if chunk exceeds per-chunk allocation
            if self.compression_enabled and len(cleaned_text) > effective_max_chunk:
                formatted_text = compress_chunk_text(cleaned_text, max_chars=effective_max_chunk)
            else:
                formatted_text = cleaned_text

            doc_attr = f' doc_id="{doc_id}"' if doc_id else ""
            part = f'<UNTRUSTED_DOCUMENT_DATA source="{source}" page="{page_num}"{doc_attr}>\n{formatted_text}\n</UNTRUSTED_DOCUMENT_DATA>'
            part_len = len(part)

            if total_chars + (len("\n\n") if context_parts else 0) + part_len > self.max_context_chars:
                if not context_parts:
                    # If first chunk exceeds budget, truncate it to fit inside the budget
                    tag_prefix = f'<UNTRUSTED_DOCUMENT_DATA source="{source}" page="{page_num}"{doc_attr}>\n'
                    tag_suffix = '\n</UNTRUSTED_DOCUMENT_DATA>'
                    overhead = len(tag_prefix) + len(tag_suffix)
                    allowed_text_len = max(0, self.max_context_chars - overhead)
                    truncated_text = formatted_text[:allowed_text_len]
                    fitted_part = f"{tag_prefix}{truncated_text}{tag_suffix}"
                    if len(fitted_part) <= self.max_context_chars:
                        context_parts.append(fitted_part)
                    else:
                        context_parts.append(fitted_part[:self.max_context_chars])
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

            separator_len = len("\n\n") if context_parts else 0
            context_parts.append(part)
            total_chars += part_len + separator_len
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
