from pydantic import BaseModel, Field

class ToolCall(BaseModel):
    id: str
    name: str
    args: dict

class LLMResponse(BaseModel):
    response_context: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str


fails = LLMResponse(response_context="hi",finish_reason="Done")
success = ToolCall(id="000",name="test",args={"1":0})

print(fails.tool_calls)