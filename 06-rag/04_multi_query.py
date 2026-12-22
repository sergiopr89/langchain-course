
from operator import itemgetter
from pydantic import BaseModel, Field
from langchain_core.documents import Document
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
    search_kwargs={"k": 2}
)

model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0
)


# Structured query generation
class SearchQueries(BaseModel):
    queries: list[str] = Field(
        description="Three alternative semantic search queries",
        min_length=3,
        max_length=3
    )


query_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Generate three alternative semantic search queries
for the user's question.

Explore different relevant perspectives.
Preserve the original intent and constraints.
Do not answer the question."""
    ),
    ("human", "{question}")
])


query_chain = (
    query_prompt
    | model.with_structured_output(
        SearchQueries,
        method="json_schema"
    )
    | RunnableLambda(lambda output: output.queries)
)


# Merge and deduplicate retrieved documents
def merge_documents(
    batches: list[list[Document]]
) -> list[Document]:

    unique = {}

    for docs in batches:
        for doc in docs:
            key = (
                doc.metadata.get("_collection_name"),
                doc.metadata.get("_id", doc.id)
            )

            if key[1] is None:
                key = doc.page_content

            unique.setdefault(key, doc)

    return list(unique.values())


def format_docs(docs):
    return "\n\n".join(
        f"[{i}] {doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )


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


chain = (
    {"question": RunnablePassthrough()}

    | RunnablePassthrough.assign(
        generated_queries=query_chain
    )

    | RunnablePassthrough.assign(
        queries=lambda x: [
            x["question"],
            *x["generated_queries"]
        ]
    )

    | RunnablePassthrough.assign(
        retrieved_batches=(
            RunnableLambda(itemgetter("queries"))
            | retriever.map()
        )
    )

    | RunnablePassthrough.assign(
        documents=(
            RunnableLambda(itemgetter("retrieved_batches"))
            | merge_documents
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

    result = chain.invoke(
        question,
        config={"max_concurrency": 4}
    )

    print("\n--- QUERIES AND RETRIEVAL ---")

    for query, docs in zip(
        result["queries"],
        result["retrieved_batches"]
    ):
        print(f"\nQuery: {query}")

        for doc in docs:
            print(f"  - {doc.page_content}")

    print("\n--- MERGED CONTEXT ---")
    print(result["context"])

    print("\n--- ANSWER ---")
    print(result["answer"])
