import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from backend.app.main import app
from backend.app.core.services import cache_service, memory_manager, rag_service

client = TestClient(app)

@pytest.fixture(autouse=True)
def mock_retrieval_and_assembly():
    # Clear caches and histories
    cache_service.clear()
    memory_manager.clear_all()
    # Mock retrieval and assembly to bypass Qdrant service and return fake chunks/context
    with patch.object(rag_service.strategy_executor, "execute") as mock_exec, \
         patch.object(rag_service.context_assembler, "assemble") as mock_assemble:
        mock_exec.return_value = [{"chunk_id": "1"}]
        mock_assemble.return_value = ("Dummy context text", [{"source": "docA.txt", "doc_id": "docA"}])
        yield
    cache_service.clear()
    memory_manager.clear_all()


def test_basic_followup_resolution():
    """
    Scenario 1: Basic follow-up entity resolution
    """
    with patch("backend.app.llm.ollama_service.OllamaService.generate") as mock_llm:
        mock_llm.side_effect = [
            "RoboLift is a warehouse robot released in 2024.", # Turn 1 answer
            "Who makes RoboLift?",                             # Turn 2 query resolution
            "Acme Robotics makes RoboLift."                    # Turn 2 answer
        ]
        
        # Turn 1
        res1 = client.post("/api/v1/query", json={"query": "What is RoboLift?", "session_id": "session_123"})
        assert res1.status_code == 200
        assert "RoboLift is a warehouse robot" in res1.json()["answer"]
        
        # Turn 2
        res2 = client.post("/api/v1/query", json={"query": "Who makes it?", "session_id": "session_123"})
        assert res2.status_code == 200
        assert "Acme Robotics makes RoboLift" in res2.json()["answer"]
        
        # Verify memory was updated
        history = memory_manager.get_history("session_123")
        assert len(history) == 2
        assert history[0][0] == "What is RoboLift?"
        assert history[1][0] == "Who makes it?"


def test_multi_turn_followup():
    """
    Scenario 2: Multi-turn follow-up
    """
    with patch("backend.app.llm.ollama_service.OllamaService.generate") as mock_llm:
        mock_llm.side_effect = [
            "RoboLift is a warehouse robot.",  # Turn 1 answer
            "Who makes RoboLift?",             # Turn 2 resolution
            "Acme Robotics makes RoboLift.",   # Turn 2 answer
            "How much can RoboLift carry?",    # Turn 3 resolution
            "RoboLift can carry up to 500 kg." # Turn 3 answer
        ]
        
        # Turn 1
        client.post("/api/v1/query", json={"query": "What is RoboLift?", "session_id": "sess_multi"})
        # Turn 2
        client.post("/api/v1/query", json={"query": "Who makes it?", "session_id": "sess_multi"})
        # Turn 3
        res3 = client.post("/api/v1/query", json={"query": "How much can it carry?", "session_id": "sess_multi"})
        
        assert res3.json()["answer"] == "RoboLift can carry up to 500 kg."


def test_topic_switching():
    """
    Scenario 3: Topic switching
    """
    with patch("backend.app.llm.ollama_service.OllamaService.generate") as mock_llm:
        mock_llm.side_effect = [
            "RoboLift is a warehouse robot.",                             # Turn 1 answer
            "Visakhapatnam has a tropical wet and dry climate."            # Turn 2 answer
        ]
        
        # Turn 1
        client.post("/api/v1/query", json={"query": "What is RoboLift?", "session_id": "sess_topic"})
        # Turn 2
        res2 = client.post("/api/v1/query", json={"query": "What is the climate like in Visakhapatnam?", "session_id": "sess_topic"})
        
        assert res2.json()["answer"] == "Visakhapatnam has a tropical wet and dry climate."


def test_session_isolation():
    """
    Scenario 4: Session isolation
    """
    with patch("backend.app.llm.ollama_service.OllamaService.generate") as mock_llm:
        mock_llm.side_effect = [
            "RoboLift is a warehouse robot.",  # Session A Turn 1 answer
            "CLARIFICATION_REQUIRED"           # Session B Turn 1 resolution (fails to resolve)
        ]
        
        # Session A
        client.post("/api/v1/query", json={"query": "What is RoboLift?", "session_id": "session_A"})
        
        # Session B
        res_B = client.post("/api/v1/query", json={"query": "Who makes it?", "session_id": "session_B"})
        assert "clarify" in res_B.json()["answer"].lower()


def test_document_scope_and_conversation_context():
    """
    Scenario 5: Document scope + conversation context
    """
    with patch("backend.app.llm.ollama_service.OllamaService.generate") as mock_llm:
        mock_llm.side_effect = [
            "Nagarjuna Institute is an educational institute.", # Turn 1 answer
            "When was Nagarjuna Institute's Data Science program introduced?", # Turn 2 resolution
            "Nagarjuna Institute's Data Science program was introduced in 2022." # Turn 2 answer
        ]
        
        client.post("/api/v1/query", json={"query": "Tell me about Nagarjuna Institute.", "session_id": "sess_scope"})
        res2 = client.post("/api/v1/query", json={"query": "When was its Data Science program introduced?", "session_id": "sess_scope"})
        
        assert "2022" in res2.json()["answer"]


def test_ambiguous_reference_handling():
    """
    Scenario 6: Ambiguous reference handling
    """
    with patch("backend.app.llm.ollama_service.OllamaService.generate") as mock_llm:
        mock_llm.return_value = "CLARIFICATION_REQUIRED"
        
        res = client.post("/api/v1/query", json={"query": "Who makes it?", "session_id": "sess_ambig"})
        assert res.status_code == 200
        assert "clarify" in res.json()["answer"].lower()


def test_cache_and_session_isolation():
    """
    Scenario 7: Cache + session isolation
    """
    with patch("backend.app.llm.ollama_service.OllamaService.generate") as mock_llm:
        mock_llm.side_effect = [
            "RoboLift is a robot.",           # Session A Turn 1 answer
            "Who makes RoboLift?",             # Session A Turn 2 resolution
            "Acme Robotics makes RoboLift.",   # Session A Turn 2 answer
            "CLARIFICATION_REQUIRED"           # Session B Turn 1 resolution (misses A's cache!)
        ]
        
        # Session A
        client.post("/api/v1/query", json={"query": "What is RoboLift?", "session_id": "sess_A"})
        client.post("/api/v1/query", json={"query": "Who makes it?", "session_id": "sess_A"})
        
        # Session B -> should NOT hit cache because session_id is different
        res_B = client.post("/api/v1/query", json={"query": "Who makes it?", "session_id": "sess_B"})
        assert "clarify" in res_B.json()["answer"].lower()


def test_existing_rag_behavior_remains_unchanged():
    """
    Scenario 8: Existing RAG behavior remains unchanged
    """
    with patch("backend.app.llm.ollama_service.OllamaService.generate") as mock_llm:
        mock_llm.return_value = "Standard response"
        res = client.post("/api/v1/query", json={"query": "Standard RAG query", "session_id": None})
        assert res.status_code == 200
        assert res.json()["answer"] == "Standard response"


def test_self_contained_pronoun_turn_1():
    """
    Scenario 9: Self-contained possessives/pronouns on Turn 1 do not trigger clarification
    """
    with patch("backend.app.llm.ollama_service.OllamaService.generate") as mock_llm:
        mock_llm.return_value = "RoboLift has a capacity of 500kg."
        res = client.post("/api/v1/query", json={
            "query": "Who makes RoboLift, and what is its maximum carrying capacity?",
            "session_id": "session_turn1_self"
        })
        assert res.status_code == 200
        assert "500kg" in res.json()["answer"]
        assert "clarify" not in res.json()["answer"].lower()


def test_ambiguous_pronoun_turn_1():
    """
    Scenario 10: Ambiguous pronouns on Turn 1 without antecedent trigger clarification
    """
    with patch("backend.app.llm.ollama_service.OllamaService.generate") as mock_llm:
        mock_llm.return_value = "CLARIFICATION_REQUIRED"
        res = client.post("/api/v1/query", json={
            "query": "Who makes it?",
            "session_id": "session_turn1_ambig"
        })
        assert res.status_code == 200
        assert "clarify" in res.json()["answer"].lower()
