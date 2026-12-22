from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import (
    QdrantVectorStore,
    FastEmbedSparse,
    RetrievalMode
)
from qdrant_client import models


dense_embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)


texts = [
    "Kubernetes orchestrates containerized applications.",

    "Docker builds and runs container images.",

    "Terraform provisions cloud infrastructure.",

    "Prometheus collects and stores time-series metrics.",

    "Grafana provides visualization and dashboards.",

    "CrashLoopBackOff indicates that a Kubernetes "
    "container repeatedly fails and restarts.",

    "ImagePullBackOff occurs when Kubernetes cannot "
    "retrieve a container image from a registry.",

    "Kubernetes provides self-healing by restarting "
    "failed containers and replacing unhealthy pods.",

    "OOMKilled indicates that a container exceeded "
    "its available memory limit.",

    "MongoDB error E11000 indicates a duplicate key "
    "violation in a unique index.",

    "PostgreSQL error 23505 indicates a unique "
    "constraint violation.",

    "Electric guitars use pickups to convert string "
    "vibrations into electrical signals."
]

documents = [
    Document(
        page_content=text,
        metadata={"source": f"doc_{i}"}
    )
    for i, text in enumerate(texts, start=1)
]


vector_store = QdrantVectorStore.from_documents(
    documents=documents,
    embedding=dense_embeddings,
    sparse_embedding=sparse_embeddings,
    url="http://localhost:6333",
    collection_name="langcourse_hybrid",

    retrieval_mode=RetrievalMode.HYBRID,

    vector_name="dense",
    sparse_vector_name="sparse",

    distance=models.Distance.COSINE,

    sparse_vector_params={
        "modifier": models.Modifier.IDF
    },

    ids=list(range(1, len(documents) + 1))
)

print(f"Indexed {len(documents)} documents")
