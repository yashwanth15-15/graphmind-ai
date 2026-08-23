from typing import Protocol

class LLMService(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Generates a response from the LLM given a system prompt and a user prompt.
        """
        pass
