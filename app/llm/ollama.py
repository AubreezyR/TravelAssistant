import httpx
from httpx import Response
from .base import LLMProvider
from .schemas import LLMResponse,ToolCall
from uuid import uuid4
from ..agent.tool_registry import ToolDefinition

timeout = httpx.Timeout(
    connect=10.0,
    read=180.0,
    write=10.0,
    pool=10.0
)


class OllamaProvider(LLMProvider):

    def format_tools(self,tools:list[ToolDefinition]):
        formated_tools =[]
        for tool in tools:
            ftool ={
                "type":"function",
                "function":{
                    "name":tool.name,
                    "description":tool.description,
                    "parameters":tool.args_schema.model_json_schema()
                }
            }
            formated_tools.append(ftool)

        return formated_tools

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
            tools: list[ToolDefinition] | None = None,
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

        if tools:
            payload["tools"] = self.format_tools(tools)

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url="http://localhost:11434/api/chat",
                json= payload
                

            )
            response.raise_for_status()
       
        return self.parse_response(response=response)


def main():
    provider = OllamaProvider()

    # Create two sample tool definitions
    weather_tool = ToolDefinition(
        name="search_weather",
        description="Retrieve weather information for a city.",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string"}
            },
            "required": ["city"]
        },
        function=lambda city: f"Weather for {city}"
    )

    destination_tool = ToolDefinition(
        name="search_destinations",
        description="Find travel destinations.",
        parameters={
            "type": "object",
            "properties": {
                "country": {"type": "string"}
            },
            "required": ["country"]
        },
        function=lambda country: f"Destinations in {country}"
    )

    # Format tools for Ollama
    formatted_tools = provider.format_tools([
        weather_tool,
        destination_tool
    ])

    print("\n--- Formatted Tools ---")
    print(formatted_tools)

    # Verify output
    assert len(formatted_tools) == 2
    assert formatted_tools[0]["type"] == "function"
    assert formatted_tools[0]["function"]["name"] == "search_weather"
    assert formatted_tools[1]["function"]["name"] == "search_destinations"

    print("\nAll tests passed!")


if __name__ == "__main__":
    main()