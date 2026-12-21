from typing import Literal
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama


class Incident(BaseModel):
    category: str = Field(
        description="Technical category of the incident"
    )
    severity: Literal["low", "medium", "high", "critical"]
    component: str
    requires_action: bool
    recommendation: str


model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0
)

structured_model = model.with_structured_output(
    Incident,
    method="json_schema"
)

result = structured_model.invoke(
    """
    A Kubernetes pod keeps restarting because
    it exceeds its configured memory limit.
    """
)

print(result)
print(type(result))
print(result.severity)
print(result.model_dump_json(indent=2))
