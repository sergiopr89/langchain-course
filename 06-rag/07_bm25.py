from langchain_qdrant import FastEmbedSparse


embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)

texts = [
    "Kubernetes",
    "Kubernetes Kubernetes Kubernetes",
    "Kubernetes orchestrates containerized applications.",
    "Kubernetes orchestrates containerized applications "
    "and manages distributed workloads across multiple nodes."
]

vectors = embeddings.embed_documents(texts)

query = embeddings.embed_query("Kubernetes")

print("\n--- QUERY VECTOR ---")
print(query)

for text, vector in zip(texts, vectors):
    print(f"\n--- DOCUMENT ---")
    print(text)

    print("\nSparse vector:")

    for index, value in zip(
        vector.indices,
        vector.values
    ):
        print(f"Index: {index} | Weight: {value:.6f}")

    print("\nShared dimensions with query:")

    query_indices = set(query.indices)

    for index, value in zip(
        vector.indices,
        vector.values
    ):
        if index in query_indices:
            print(f"Index: {index} | Weight: {value:.6f}")
