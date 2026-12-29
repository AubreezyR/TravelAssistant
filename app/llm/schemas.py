from pydantic import BaseModel, Field

class ToolCall(BaseModel):
    id: str
    name: str
    args: dict

class LLMResponse(BaseModel):
    response_context: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str