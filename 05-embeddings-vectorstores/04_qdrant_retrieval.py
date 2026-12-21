from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models


embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="langcourse"
)

results = vector_store.similarity_search(
    "Infrastructure as code",
    k=2
)

for doc in results:
    print(doc.page_content)

# Filter using Qdrant
results = vector_store.similarity_search(
    query="Electrical signals",
    k=2,
    filter=models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.category",
                match=models.MatchValue(
                    value="infrastructure"
                )
            )
        ]
    )
)

print("\nFiltered: ")
for doc in results:
    print(doc.page_content)