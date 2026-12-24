
from pathlib import Path
from collections import Counter
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    TypeAdapter,
    model_validator
)
from qdrant_client import QdrantClient


# 1. Evaluation sample schema

class EvaluationSample(BaseModel):

    id: str
    question: str = Field(min_length=1)
    relevant_document_ids: list[int]
    reference_answer: str = Field(min_length=1)

    category: Literal[
        "factual",
        "lexical",
        "semantic",
        "multi_document",
        "unanswerable"
    ]

    answerable: bool

    @model_validator(mode="after")
    def validate_ground_truth(self):

        if self.answerable and not self.relevant_document_ids:
            raise ValueError(
                "Answerable questions require relevant documents"
            )

        if not self.answerable and self.relevant_document_ids:
            raise ValueError(
                "Unanswerable questions must not have relevant documents"
            )

        if len(set(self.relevant_document_ids)) != len(
            self.relevant_document_ids
        ):
            raise ValueError("Duplicate document IDs")

        return self


# 2. Load and validate dataset

dataset_path = (
    Path(__file__).parent
    / "data"
    / "evaluation_dataset.json"
)

adapter = TypeAdapter(list[EvaluationSample])

dataset = adapter.validate_json(
    dataset_path.read_text(encoding="utf-8")
)

sample_ids = [sample.id for sample in dataset]

if len(sample_ids) != len(set(sample_ids)):
    raise ValueError("Duplicate evaluation sample IDs")


# 3. Connect to Qdrant

client = QdrantClient(
    url="http://localhost:6333"
)

collection_name = "langcourse_hybrid"


# 4. Validate reference document IDs

expected_ids = {
    doc_id
    for sample in dataset
    for doc_id in sample.relevant_document_ids
}

points = client.retrieve(
    collection_name=collection_name,
    ids=sorted(expected_ids),
    with_payload=True,
    with_vectors=False
)

documents = {
    point.id: point.payload["page_content"]
    for point in points
}

missing_ids = expected_ids - documents.keys()

if missing_ids:
    raise ValueError(
        f"Missing ground truth documents: {missing_ids}"
    )


# 5. Dataset statistics

categories = Counter(
    sample.category
    for sample in dataset
)

answerable_count = sum(
    sample.answerable
    for sample in dataset
)

print("\n--- DATASET SUMMARY ---")

print(f"Samples: {len(dataset)}")
print(f"Answerable: {answerable_count}")
print(f"Unanswerable: {len(dataset) - answerable_count}")
print(f"Unique reference documents: {len(expected_ids)}")

print("\n--- CATEGORIES ---")

for category, count in categories.items():
    print(f"{category}: {count}")


# 6. Inspect ground truth

for sample in dataset:

    print(f"\n--- {sample.id} ---")
    print(f"Question: {sample.question}")
    print(f"Category: {sample.category}")
    print(f"Answerable: {sample.answerable}")

    print("\nRelevant documents:")

    for doc_id in sample.relevant_document_ids:
        print(f"[{doc_id}] {documents[doc_id]}")

    if not sample.relevant_document_ids:
        print("(none)")

    print("\nReference answer:")
    print(sample.reference_answer)

print("\nDataset validation completed successfully.")
