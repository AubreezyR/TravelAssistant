import httpx
from httpx import Response
from .base import LLMProvider
from .schemas import LLMResponse,ToolCall
from uuid import uuid4
import asyncio

timeout = httpx.Timeout(
    connect=10.0,
    read=180.0,
    write=10.0,
    pool=10.0
)


class OllamaProvider(LLMProvider):

    def parse_response(self,response:Response) -> LLMResponse:
        response_json = response.json()
        message = response_json.get("message",{})
        message_content =  message.get("content") or None
        tool_calls_raw = message.get("tool_calls",[])
        tool_calls = []
        if tool_calls_raw:
            for tool in tool_calls_raw:
                tool_id = tool.get("id") or str(uuid4())
                name = tool["function"]["name"]
                args = tool["function"]["arguments"]
                tc = ToolCall(id=tool_id,name=name,args=args)
                tool_calls.append(tc)
        done_reason = response_json["done_reason"]

        llm_response = LLMResponse(response_context=message_content,tool_calls=tool_calls,finish_reason=done_reason)
        return llm_response
        
    async def generate_response(
            self,system_prompt,
            messages,
            response_schema = None
    ) -> LLMResponse:
        ollama_messages = [
            {
                "role":"system",
                "content":system_prompt
            },
            *messages
        ]
        
        payload = {
                    "model": "gemma4:12b",
                    "messages": ollama_messages,
                    "stream":False,
                    
                }
        if response_schema:
            payload["format"] = response_schema.model_json_schema()

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url="http://localhost:11434/api/chat",
                json= payload
                

            )
            response.raise_for_status()
       
        return self.parse_response(response=response)

    
async def main():
    provider = OllamaProvider()

    response = await provider.generate_response(
        system_prompt="You are a helpful assistant.",
        messages=[
            {
                "role": "user",
                "content": "Hello! How are you?"
            }
        ]
    )

    print("\n--- LLM Response ---")
    print(response)

    assert response.response_context is not None
    assert isinstance(response.response_context, str)
    assert response.tool_calls == []
    assert response.finish_reason == "stop"

    print("\nAll tests passed!")


if __name__ == "__main__":
    asyncio.run(main())