from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0,
)

messages = [
    SystemMessage(
        content="You are a senior software architect. "
                "Explain technical concepts clearly and concisely."
    ),
    HumanMessage(
        content="What is the difference between LangChain and LangGraph?"
    ),
]

response = model.invoke(messages)

print(response.content)
