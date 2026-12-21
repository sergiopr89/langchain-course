from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="langcourse"
)


"""
# Without score threshold
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)
"""
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 3,
        "score_threshold": 0.7
    }
)
"""
# With Maximal Marginal Relevance (MMR)
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 2,
        "fetch_k": 4,
        "lambda_mult": 0.5
    }
)
"""

results = retriever.invoke(
    "How can I manage containerized workloads?"
)

for doc in results:
    print(doc.page_content)
