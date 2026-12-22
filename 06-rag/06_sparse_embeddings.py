from langchain_qdrant import FastEmbedSparse
from langchain_ollama import OllamaEmbeddings


dense_embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)

text = "Kubernetes orchestrates containerized applications."

dense = dense_embeddings.embed_query(text)
sparse = sparse_embeddings.embed_query(text)


print("\n--- DENSE EMBEDDING ---")
print(f"Dimensions: {len(dense)}")
print(f"First 10 values: {dense[:10]}")


print("\n--- SPARSE EMBEDDING ---")
print(f"Non-zero dimensions: {len(sparse.indices)}")
print(f"Indices: {sparse.indices}")
print(f"Values: {sparse.values}")


print("\n--- SPARSE REPRESENTATION ---")
for index, value in zip(sparse.indices, sparse.values):
    print(f"Dimension {index}: {value:.4f}")
