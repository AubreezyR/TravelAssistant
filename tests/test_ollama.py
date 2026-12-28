
import pytest
from unittest.mock import Mock, AsyncMock, patch
from app.llm.ollama import OllamaProvider
from app.agent.tool_registry import ToolDefinition


def test_parse_tool_call():
    # Arrange: create a fake Ollama response
    fake_response = Mock()

    fake_response.json.return_value = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "search_weather",
                        "arguments": {
                            "city": "Tokyo"
                        }
                    }
                }
            ]
        },
        "done_reason": "stop"
    }

    # Act: pass the fake response to our parser
    provider = OllamaProvider()
    result = provider.parse_response(fake_response)

    # Assert: verify the parsed result
    assert result.response_context is None
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "search_weather"
    assert result.tool_calls[0].args == {"city": "Tokyo"}
    assert result.finish_reason == "stop"
    assert isinstance(result.tool_calls[0].id, str)
    assert len(result.tool_calls[0].id) > 0

@pytest.mark.asyncio
async def test_generate_response_sends_tools():

    # Arrange: create a sample tool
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

    # Mock Ollama's HTTP response
    fake_response = Mock()
    fake_response.json.return_value = {
        "message": {
            "role": "assistant",
            "content": "I can help with the weather.",
        },
        "done_reason": "stop"
    }
    fake_response.raise_for_status = Mock()

    # Mock the HTTP client's post method
    mock_post = AsyncMock(return_value=fake_response)

    with patch("app.llm.ollama.httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = mock_post

        provider = OllamaProvider()

        await provider.generate_response(
            system_prompt="You are a travel assistant.",
            messages=[
                {"role": "user", "content": "What's the weather in Tokyo?"}
            ],
            tools=[weather_tool]
        )

    # Assert: inspect the HTTP request payload
    request_payload = mock_post.call_args.kwargs["json"]

    assert "tools" in request_payload
    assert len(request_payload["tools"]) == 1
    assert request_payload["tools"][0]["function"]["name"] == "search_weather"
    assert request_payload["tools"][0]["function"]["parameters"] == weather_tool.parameters