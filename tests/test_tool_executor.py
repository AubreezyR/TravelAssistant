from app.agent.tool_registry import ToolRegistry, ToolDefinition
from app.agent.executor import ToolExecutor
from app.llm.schemas import ToolCall
from app.tools.weather import WeatherArguments, get_weather


def create_executor():
    registry = ToolRegistry()

    weather_tool = ToolDefinition(
        name="get_weather",
        description="Returns weather for a city",
        args_schema=WeatherArguments,
        function=get_weather
    )

    registry.register_tool(weather_tool)

    return ToolExecutor(registry)

def test_execute_weather_tool():
    executor = create_executor()

    tool_call = ToolCall(
        id="123",
        name="get_weather",
        args={"city": "Tokyo"}
    )

    result = executor.execute_tool(tool_call)

    assert result == {
        "city": "Tokyo",
        "temperature": 22,
        "unit": "C"
    }

import pytest
from pydantic import ValidationError


def test_execute_tool_rejects_invalid_arguments():
    executor = create_executor()

    tool_call = ToolCall(
        id="124",
        name="get_weather",
        args={"city": "Tokyo", "country": "Japan"}
    )
    with pytest.raises(ValidationError):
        executor.execute_tool(tool_call)

def test_execute_tool_rejects_unknown_tool():
    executor = create_executor()

    tool_call = ToolCall(
        id="125",
        name="get_flight_prices",
        args={"city": "Tokyo"}
    )

    with pytest.raises(ValueError):
        executor.execute_tool(tool_call)