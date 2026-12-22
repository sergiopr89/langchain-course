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


# Hypothetical document generation
hyde_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Generate a short hypothetical technical document
that would answer the user's question.

Write in a declarative, informative style.
Use relevant technical terminology.
Limit the document to one paragraph.
Return only the hypothetical document."""
    ),
    ("human", "{question}")
])


hyde_chain = (
    hyde_prompt
    | model
    | StrOutputParser()
)


# Final answer generation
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


chain = (
    {"question": RunnablePassthrough()}

    | RunnablePassthrough.assign(
        hypothetical_document=hyde_chain
    )

    | RunnablePassthrough.assign(
        documents=(
            RunnableLambda(
                itemgetter("hypothetical_document")
            )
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

    print("\n--- ORIGINAL QUESTION ---")
    print(result["question"])

    print("\n--- HYPOTHETICAL DOCUMENT ---")
    print(result["hypothetical_document"])

    print("\n--- RETRIEVED DOCUMENTS ---")
    print(result["context"])

    print("\n--- ANSWER ---")
    print(result["answer"])
