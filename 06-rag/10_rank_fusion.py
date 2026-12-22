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


vector_store = QdrantVectorStore.from_existing_collection(
    embedding=dense_embeddings,
    sparse_embedding=sparse_embeddings,
    url="http://localhost:6333",
    collection_name="langcourse_hybrid",
    retrieval_mode=RetrievalMode.HYBRID,
    vector_name="dense",
    sparse_vector_name="sparse"
)


fusion_methods = {
    "RRF": models.Fusion.RRF,
    "DBSF": models.Fusion.DBSF
}


while True:
    query = input("\nQuery: ")

    if query.lower() in ("exit", "quit"):
        break

    for name, fusion in fusion_methods.items():

        results = vector_store.similarity_search_with_score(
            query,
            k=5,
            hybrid_fusion=models.FusionQuery(
                fusion=fusion
            )
        )

        print(f"\n--- {name} ---")

        for rank, (doc, score) in enumerate(
            results, start=1
        ):
            print(
                f"{rank}. [{score:.4f}] "
                f"{doc.page_content}"
            )
