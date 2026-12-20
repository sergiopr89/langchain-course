from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0,
)

parser = StrOutputParser()

# Three independent prompts
explanation_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in the context of {technology}."
)

code_prompt = ChatPromptTemplate.from_template(
    "Provide a Python code example illustrating {topic}."
)

risks_prompt = ChatPromptTemplate.from_template(
    "Identify three potential risks related to {topic}."
)

# Create individual chains
explanation_chain = explanation_prompt | model | parser
code_chain = code_prompt | model | parser
risks_chain = risks_prompt | model | parser

# Execute all branches in parallel
parallel_chain = RunnableParallel(
    explanation=explanation_chain,
    code=code_chain,
    risks=risks_chain,
)

result = parallel_chain.invoke({
    "topic": "Kubernetes reconciliation loops",
    "technology": "Kubernetes Operators",
})

print("EXPLANATION")
print(result["explanation"])

print("\nCODE")
print(result["code"])

print("\nRISKS")
print(result["risks"])
