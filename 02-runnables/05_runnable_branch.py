from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch

model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0,
)

parser = StrOutputParser()

# Specialized prompts
kubernetes_prompt = ChatPromptTemplate.from_template(
    "You are a Kubernetes expert. Answer: {question}"
)

python_prompt = ChatPromptTemplate.from_template(
    "You are a Python expert. Answer: {question}"
)

general_prompt = ChatPromptTemplate.from_template(
    "You are a general technical assistant. Answer: {question}"
)

# Individual chains
kubernetes_chain = kubernetes_prompt | model | parser
python_chain = python_prompt | model | parser
general_chain = general_prompt | model | parser

# Conditional routing
branch = RunnableBranch(
    (
        lambda x: "kubernetes" in x["question"].lower(),
        kubernetes_chain,
    ),
    (
        lambda x: "python" in x["question"].lower(),
        python_chain,
    ),
    general_chain,  # Default branch
)

# Execute
questions = [
    "How do Kubernetes controllers work?",
    "Explain Python decorators",
    "What is a distributed system?",
]

for question in questions:
    print(f"\nQUESTION: {question}")

    result = branch.invoke({
        "question": question
    })

    print(result)
