import pytest
from backend.app.rag.context import ContextAssembler, compress_chunk_text


def test_compress_chunk_text_preserves_sentence_boundaries():
    text = "Sentence one is important. Sentence two provides additional context. Sentence three is extra detail."
    # Compress to fit within ~60 chars
    compressed = compress_chunk_text(text, max_chars=60)
    assert "Sentence one is important." in compressed
    assert " [...]" in compressed
    assert len(compressed) <= 60


def test_compression_prevents_single_chunk_context_starvation():
    """
    When one chunk is huge (3000 chars) and secondary chunks are small (200 chars),
    context compression ensures all chunks fit into the budget without secondary chunks being dropped.
    """
    assembler = ContextAssembler(
        max_context_chars=2000,
        compression_enabled=True,
        compression_max_chunk_chars=600
    )

    huge_chunk = "Lead fact about primary entity. " + ("Extra boilerplate text that fills up context. " * 60)
    small_chunk_2 = "Secondary document provides key numerical specification: 500kg payload."
    small_chunk_3 = "Tertiary document states battery lasts for 10 hours."

    chunks = [
        {"chunk_id": "c1", "source": "huge_doc.txt", "text": huge_chunk, "score": 0.95, "page_number": 1},
        {"chunk_id": "c2", "source": "spec_doc.txt", "text": small_chunk_2, "score": 0.90, "page_number": 1},
        {"chunk_id": "c3", "source": "battery_doc.txt", "text": small_chunk_3, "score": 0.85, "page_number": 1},
    ]

    context_str, sources = assembler.assemble(chunks)

    # All 3 documents should be preserved in sources and context
    assert len(sources) == 3
    source_names = [s["source"] for s in sources]
    assert "huge_doc.txt" in source_names
    assert "spec_doc.txt" in source_names
    assert "battery_doc.txt" in source_names

    assert "Lead fact about primary entity." in context_str
    assert "500kg payload" in context_str
    assert "10 hours" in context_str
    assert len(context_str) <= 2000


def test_compression_disabled_maintains_original_behavior():
    assembler = ContextAssembler(
        max_context_chars=400,
        compression_enabled=False
    )
    chunk = "Short chunk text."
    context_str, sources = assembler.assemble([
        {"chunk_id": "c1", "source": "doc.txt", "text": chunk, "score": 0.9, "page_number": 1}
    ])
    assert chunk in context_str
    assert len(sources) == 1
