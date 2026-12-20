import asyncio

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


# 1. INVOKE: single synchronous execution
print("\n--- INVOKE ---")
result = chain.invoke({
    "topic": "Reconciliation loops",
    "technology": "Kubernetes",
})
print(result)


# 2. BATCH: multiple inputs
print("\n--- BATCH ---")
results = chain.batch([
    {
        "topic": "Pods",
        "technology": "Kubernetes",
    },
    {
        "topic": "Deployments",
        "technology": "Kubernetes",
    },
])
for result in results:
    print(result)
    print("---")


# 3. STREAM: incremental output
print("\n--- STREAM ---")
for chunk in chain.stream({
    "topic": "Event-driven architecture",
    "technology": "Distributed systems",
}):
    print(chunk, end="", flush=True)

print()


# 4. AINVOKE: asynchronous execution
async def main():
    print("\n--- AINVOKE ---")

    result = await chain.ainvoke({
        "topic": "Dependency injection",
        "technology": "Python",
    })

    print(result)


asyncio.run(main())
