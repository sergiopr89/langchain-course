from sentence_transformers import CrossEncoder


model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)

query = "How can I automatically recover failed containers?"

documents = [
    "Kubernetes provides self-healing by restarting "
    "failed containers and replacing unhealthy pods.",

    "Docker builds and runs container images.",

    "CrashLoopBackOff indicates that a Kubernetes "
    "container repeatedly fails and restarts.",

    "Terraform provisions cloud infrastructure.",

    "Electric guitars use pickups to convert string "
    "vibrations into electrical signals."
]


pairs = [
    (query, document)
    for document in documents
]

scores = model.predict(pairs)

ranked = sorted(
    zip(documents, scores),
    key=lambda x: x[1],
    reverse=True
)


print(f"\nQUERY: {query}")

for rank, (document, score) in enumerate(
    ranked, start=1
):
    print(f"\n{rank}. Score: {score:.4f}")
    print(document)
