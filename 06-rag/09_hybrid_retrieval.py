from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import (
    QdrantVectorStore,
    FastEmbedSparse,
    RetrievalMode
)


dense_embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)


common_config = {
    "url": "http://localhost:6333",
    "collection_name": "langcourse_hybrid",
    "vector_name": "dense",
    "sparse_vector_name": "sparse"
}


dense_store = QdrantVectorStore.from_existing_collection(
    **common_config,
    embedding=dense_embeddings,
    retrieval_mode=RetrievalMode.DENSE
)

sparse_store = QdrantVectorStore.from_existing_collection(
    **common_config,
    sparse_embedding=sparse_embeddings,
    retrieval_mode=RetrievalMode.SPARSE
)

hybrid_store = QdrantVectorStore.from_existing_collection(
    **common_config,
    embedding=dense_embeddings,
    sparse_embedding=sparse_embeddings,
    retrieval_mode=RetrievalMode.HYBRID
)


stores = {
    "DENSE": dense_store,
    "SPARSE": sparse_store,
    "HYBRID": hybrid_store
}


while True:
    query = input("\nQuery: ")

    if query.lower() in ("exit", "quit"):
        break

    for mode, store in stores.items():

        print(f"\n--- {mode} ---")

        results = store.similarity_search_with_score(
            query,
            k=3
        )

        for rank, (doc, score) in enumerate(
            results, start=1
        ):
            print(
                f"{rank}. [{score:.4f}] "
                f"{doc.page_content}"
            )
