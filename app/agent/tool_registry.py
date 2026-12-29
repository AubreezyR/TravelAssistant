from pydantic import BaseModel
from typing import Callable

class ToolDefinition(BaseModel):
    name: str
    description: str
    args_schema: type[BaseModel]
    function: Callable

class ToolRegistry:
    def __init__(self) -> None:
        self._tools:dict[str,ToolDefinition] = {}

    def register_tool(self,tool:ToolDefinition):
        if tool.name in self._tools:
            raise ValueError("Tool Already Registered")
        self._tools[tool.name] = tool

    def get_tool(self,tool_name):
        if tool_name not in self._tools:
            raise ValueError(f"Tool '{tool_name}' not in Registry")
        return self._tools[tool_name]

    def get_all_tool(self):
        return list(self._tools.values())
