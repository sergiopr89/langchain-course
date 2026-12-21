from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

texts = [
    "Kubernetes orchestrates containers.",
    "Docker builds container images.",
    "Terraform provisions infrastructure.",
    "The guitar is a musical instrument."
]

# Document embeddings
vectors = embeddings.embed_documents(texts)

print("Number of vectors:", len(vectors))
print("Dimensions:", len(vectors[0]))
print("First vector:", vectors[0][:10])

# Query embedding
query = "How can I orchestrate containers?"

query_vector = embeddings.embed_query(query)

print("Query dimensions:", len(query_vector))
print("Query vector:", query_vector[:10])
