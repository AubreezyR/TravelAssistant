from abc import ABC, abstractmethod
from .schemas import LLMResponse

class LLMProvider(ABC):
    @abstractmethod
    async def generate_response(self,system_prompt,messages,tools,response_schema:type[LLMResponse]) -> LLMResponse:
        pass

