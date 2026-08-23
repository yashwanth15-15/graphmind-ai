import pytest
from unittest.mock import patch
from backend.app.llm.ollama_service import OllamaService

def test_ollama_service_generate():
    service = OllamaService(model_name="test-model")
    
    with patch("backend.app.llm.ollama_service.ollama.chat") as mock_chat:
        mock_chat.return_value = {"message": {"content": "mock response"}}
        
        response = service.generate("system_prompt", "user_prompt")
        assert response == "mock response"
        mock_chat.assert_called_once()
        
def test_ollama_service_generate_error():
    service = OllamaService(model_name="test-model")
    
    with patch("backend.app.llm.ollama_service.ollama.chat") as mock_chat:
        mock_chat.side_effect = Exception("Ollama is down")
        
        with pytest.raises(Exception, match="Failed to communicate with local LLM"):
            service.generate("system_prompt", "user_prompt")
