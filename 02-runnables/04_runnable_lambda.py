
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0,
)

# Custom Python logic
def normalize_topic(data: dict) -> dict:
    topic = data["topic"].strip().lower()

    return {
        **data,
        "topic": topic,
    }

normalizer = RunnableLambda(normalize_topic)

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in the context of {technology}."
)

chain = (
    normalizer
    | prompt
    | model
    | StrOutputParser()
)

result = chain.invoke({
    "topic": "  KUBERNETES RECONCILIATION LOOPS  ",
    "technology": "Kubernetes Operators",
})

print(result)
