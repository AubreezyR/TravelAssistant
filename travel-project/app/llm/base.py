from abc import ABC, abstractmethod
from app.llm.schemas import LLMResponse
from pydantic import BaseModel

class LLMProvider(ABC):
    @abstractmethod
    async def generate_response(self,system_prompt,messages,response_schema:type[BaseModel]) -> LLMResponse:
        pass

