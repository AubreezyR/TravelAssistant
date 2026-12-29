from app.agent.tool_registry import ToolRegistry
from app.llm.schemas import ToolCall
from pydantic import ValidationError
from app.agent.tool_registry import ToolDefinition
from app.agent.tool_arguments import ToolArguments
from app.tools.weather import WeatherArguments, get_weather

class ToolExecutor:
    def __init__(self,registry:ToolRegistry):
        self.registry = registry


    def validate_tool_call(self,tool_call:ToolCall):
        tool = self.registry.get_tool(tool_call.name)
        validated_args = tool.args_schema.model_validate(tool_call.args)
        return validated_args

    def execute_tool(self,tool:ToolCall):
        validated_args = self.validate_tool_call(tool)
        function = self.registry.get_tool(tool.name).function

        return function(validated_args)
