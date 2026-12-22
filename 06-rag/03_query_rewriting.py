from operator import itemgetter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)


embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="langcourse"
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0
)


# Query rewriting prompt
rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Rewrite the user's question into an optimized
semantic search query.

Preserve the original intent.
Use precise and relevant technical terminology.
Do not answer the question.
Do not introduce unsupported assumptions.
Return only the rewritten query."""
    ),
    ("human", "{question}")
])


# Answer generation prompt
answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Answer using only the provided context.
Cite sources using their identifiers.
If the context is insufficient, say you do not know.

Context:
{context}"""
    ),
    ("human", "{question}")
])


def format_docs(docs):
    return "\n\n".join(
        f"[{i}] {doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )


# Query rewriting chain
rewrite_chain = (
    rewrite_prompt
    | model
    | StrOutputParser()
)


# Full RAG pipeline
chain = (
    {"question": RunnablePassthrough()}

    | RunnablePassthrough.assign(
        rewritten_query=rewrite_chain
    )

    | RunnablePassthrough.assign(
        documents=(
            RunnableLambda(itemgetter("rewritten_query"))
            | retriever
        )
    )

    | RunnablePassthrough.assign(
        context=(
            RunnableLambda(itemgetter("documents"))
            | format_docs
        )
    )

    | RunnablePassthrough.assign(
        answer=answer_prompt | model | StrOutputParser()
    )
)


while True:
    question = input("\nQuestion: ")

    if question.lower() in ("exit", "quit"):
        break

    result = chain.invoke(question)

    print("\n--- ORIGINAL QUERY ---")
    print(result["question"])

    print("\n--- REWRITTEN QUERY ---")
    print(result["rewritten_query"])

    print("\n--- DOCUMENTS ---")
    print(result["context"])

    print("\n--- ANSWER ---")
    print(result["answer"])
