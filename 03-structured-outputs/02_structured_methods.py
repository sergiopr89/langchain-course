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

for method in [
    "json_schema",
    "json_mode",
    "function_calling"
]:
    structured_model = model.with_structured_output(
        Incident,
        method=method,
        include_raw=True
    )

    result = structured_model.invoke(
        f"""
        Analyze a Kubernetes pod restarting due to OOM.
        Return the following structure:
        {Incident.model_json_schema()}
        """
    )

    print(f"\n--- {method} ---")
    print("Content:", result["raw"].content)
    print("Tool calls:", result["raw"].tool_calls)
    print("Parsed:", result["parsed"])
    print("Error:", result["parsing_error"])
