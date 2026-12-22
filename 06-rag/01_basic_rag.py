from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# 1. Embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 2. Vector store
vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="langcourse"
)

# 3. Retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# 4. LLM
model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0
)

# 5. Prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Answer the question using only the provided context.
If the context does not contain enough information,
say that you do not know.

Context:
{context}"""
    ),
    ("human", "{question}")
])


# 6. Context formatter
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


# 7. RAG pipeline
chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | model
    | StrOutputParser()
)

# 8. Interactive execution
while True:
    question = input("\nQuestion: ")

    if question.lower() in ("exit", "quit"):
        break

    response = chain.invoke(question)

    print(f"\nAnswer: {response}")
