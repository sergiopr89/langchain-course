from typing import Literal
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.tools import tool


@tool
def restart_pod(name: str, namespace: str) -> str:
    """Restart a Kubernetes pod."""
    return f"Simulating restart of {namespace}/{name}"

model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0
)

model_with_tools = model.bind_tools([restart_pod])

response = model_with_tools.invoke(
    "Restart nginx in production namespace"
)

print(response.tool_calls)

result = restart_pod.invoke(
    response.tool_calls[0]["args"]
)

print(result)
