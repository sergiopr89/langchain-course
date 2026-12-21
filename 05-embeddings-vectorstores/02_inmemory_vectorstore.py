from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store = InMemoryVectorStore(
    embedding=embeddings
)

documents = [
    Document(
        id="k8s",
        page_content="Kubernetes orchestrates containerized applications.",
        metadata={"category": "infrastructure"}
    ),
    Document(
        id="docker",
        page_content="Docker builds and runs container images.",
        metadata={"category": "infrastructure"}
    ),
    Document(
        id="terraform",
        page_content="Terraform provisions cloud infrastructure.",
        metadata={"category": "infrastructure"}
    ),
    Document(
        id="guitar",
        page_content="Electric guitars use pickups to convert string vibrations into electrical signals.",
        metadata={"category": "music"}
    )
]

# Index documents
ids = vector_store.add_documents(documents)

print("Indexed IDs:", ids)

# Semantic search
results = vector_store.similarity_search_with_score(
    "How can I manage containerized workloads?",
    k=2
)

for doc, score in results:
    print(f"score: {score} | ", f"id: {doc.id} | ", doc.page_content)


# Query with metadata
results = vector_store.similarity_search(
    "Electrical signals",
    k=2,
    filter=lambda doc: (
        doc.metadata["category"] == "infrastructure"
    )
)

print("\nResults for electrical signals w/ infrastructure metadata")
print("----------------------------------------------------------")
for doc in results:
    print(doc.page_content)


print("\nInspect the current vector store items")
print("---------------------------------------")
for doc_id, entry in vector_store.store.items():
    print("ID:", doc_id)
    print("Fields:", entry.keys())
    print("Vector dimensions:", len(entry["vector"]))

# Remove the guitar from the store
vector_store.delete(ids=["guitar"])
if not vector_store.get_by_ids(["guitar"]):
    print("guitar is not in documents anymore")

