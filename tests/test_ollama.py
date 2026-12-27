
from unittest.mock import Mock
from app.llm.ollama import OllamaProvider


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
