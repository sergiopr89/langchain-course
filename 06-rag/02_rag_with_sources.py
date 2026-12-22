from operator import itemgetter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda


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

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Answer using only the provided context.
Cite your sources using their identifiers, e.g. [1], [2].
Do not invent source identifiers.
If the context is insufficient, say that you do not know.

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
    {
        "question": RunnablePassthrough(),
        "documents": retriever
    }
    | RunnablePassthrough.assign(
        context=RunnableLambda(itemgetter("documents")) | format_docs # itemgetter same as lambda x: x["documents"]
    )
    | RunnablePassthrough.assign(
        answer=prompt | model | StrOutputParser()
    )
)


while True:
    question = input("\nQuestion: ")

    if question.lower() in ("exit", "quit"):
        break

    result = chain.invoke(question)

    print("\n--- ANSWER ---")
    print(result["answer"])

    print("\n--- RETRIEVED DOCUMENTS ---")

    for i, doc in enumerate(result["documents"], start=1):
        print(f"[{i}] {doc.page_content}")
        print(f"    ID: {doc.id}")
        print(f"    Metadata: {doc.metadata}")
