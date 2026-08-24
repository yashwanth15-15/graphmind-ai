import ollama
from typing import Optional, Dict, Any
from backend.app.llm.base import LLMService
from backend.app.core.config import settings

class OllamaService(LLMService):
    def __init__(
        self,
        model_name: str = "qwen2.5:3b",
        temperature: Optional[float] = None,
        num_predict: Optional[int] = None
    ):
        self.model_name = model_name
        self.temperature = temperature if temperature is not None else settings.LLM_TEMPERATURE
        self.num_predict = num_predict if num_predict is not None else settings.LLM_NUM_PREDICT

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            options: Dict[str, Any] = {
                "temperature": self.temperature,
                "num_predict": self.num_predict
            }
            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                options=options
            )
            return response["message"]["content"]
        except Exception as e:
            raise Exception(f"Failed to communicate with local LLM (Ollama): {str(e)}")
