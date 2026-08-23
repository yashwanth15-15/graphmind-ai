import ollama
from backend.app.llm.base import LLMService

class OllamaService(LLMService):
    def __init__(self, model_name: str = "qwen2.5:3b"):
        self.model_name = model_name
        
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            )
            return response["message"]["content"]
        except Exception as e:
            raise Exception(f"Failed to communicate with local LLM (Ollama): {str(e)}")
