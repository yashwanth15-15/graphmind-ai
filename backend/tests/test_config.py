import os
from backend.app.core.config import Settings

def test_config_defaults():
    # Ignore env vars for this test to ensure defaults work
    settings = Settings(_env_file=None)
    assert settings.LLM_PROVIDER == "ollama"
    assert settings.LLM_MODEL == "qwen2.5:3b"
    assert settings.EMBEDDING_MODEL == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.QDRANT_URL == "http://localhost:6333"
    assert settings.QDRANT_COLLECTION == "graphmind_documents"

def test_config_custom(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "custom_provider")
    monkeypatch.setenv("LLM_MODEL", "custom_model")
    
    settings = Settings(_env_file=None)
    assert settings.LLM_PROVIDER == "custom_provider"
    assert settings.LLM_MODEL == "custom_model"
