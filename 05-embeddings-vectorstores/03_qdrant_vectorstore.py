from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

documents = [
    Document(
        page_content="Kubernetes orchestrates containerized applications.",
        metadata={"category": "infrastructure"}
    ),
    Document(
        page_content="Docker builds and runs container images.",
        metadata={"category": "infrastructure"}
    ),
    Document(
        page_content="Terraform provisions cloud infrastructure.",
        metadata={"category": "infrastructure"}
    ),
    Document(
        page_content="Electric guitars use pickups to convert string vibrations into electrical signals.",
        metadata={"category": "music"}
    )
]

vector_store = QdrantVectorStore.from_documents(
    documents=documents,
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="langcourse",
    ids=[1, 2, 3, 4]
)

results = vector_store.similarity_search_with_score(
    "How can I manage containerized workloads?",
    k=4
)

for doc, score in results:
    print(f"{score:.4f} | {doc.page_content}")
