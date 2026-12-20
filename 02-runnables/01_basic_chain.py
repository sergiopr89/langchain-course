from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a senior software architect."),
    ("human", "Explain {topic} in the context of {technology}."),
])

chain = prompt | model | StrOutputParser()

result = chain.invoke({
    "topic": "reconciliation loops",
    "technology": "Kubernetes Operators",
})

print(result)
