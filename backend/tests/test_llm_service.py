import pytest
from unittest.mock import patch
from backend.app.llm.ollama_service import OllamaService
from backend.app.core.config import settings

def test_ollama_service_generate():
    service = OllamaService(model_name="test-model")

    with patch("backend.app.llm.ollama_service.ollama.chat") as mock_chat:
        mock_chat.return_value = {"message": {"content": "mock response"}}

        response = service.generate("system_prompt", "user_prompt")
        assert response == "mock response"
        mock_chat.assert_called_once()
        # Verify default options are passed to ollama.chat
        call_kwargs = mock_chat.call_args[1]
        assert "options" in call_kwargs
        assert call_kwargs["options"]["temperature"] == settings.LLM_TEMPERATURE
        assert call_kwargs["options"]["num_predict"] == settings.LLM_NUM_PREDICT

def test_ollama_service_custom_options():
    service = OllamaService(model_name="test-model", temperature=0.5, num_predict=128)

    with patch("backend.app.llm.ollama_service.ollama.chat") as mock_chat:
        mock_chat.return_value = {"message": {"content": "custom response"}}

        response = service.generate("system_prompt", "user_prompt")
        assert response == "custom response"
        call_kwargs = mock_chat.call_args[1]
        assert call_kwargs["options"] == {"temperature": 0.5, "num_predict": 128}

def test_ollama_service_generate_error():
    service = OllamaService(model_name="test-model")

    with patch("backend.app.llm.ollama_service.ollama.chat") as mock_chat:
        mock_chat.side_effect = Exception("Ollama is down")

        with pytest.raises(Exception, match="Failed to communicate with local LLM"):
            service.generate("system_prompt", "user_prompt")
