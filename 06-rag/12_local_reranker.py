from typing import Sequence

from pydantic import ConfigDict, Field
from sentence_transformers import CrossEncoder

from langchain_core.documents import (
    Document,
    BaseDocumentCompressor
)
from langchain_core.callbacks import Callbacks


class LocalCrossEncoderReranker(BaseDocumentCompressor):

    model_config = ConfigDict(
        arbitrary_types_allowed=True
    )

    model: CrossEncoder
    top_n: int = Field(default=3, ge=1)
    batch_size: int = Field(default=16, ge=1)

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks = None
    ) -> Sequence[Document]:

        if not documents:
            return []

        pairs = [
            (query, doc.page_content)
            for doc in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        ranked = sorted(
            zip(documents, scores),
            key=lambda x: float(x[1]),
            reverse=True
        )

        return [
            doc.model_copy(
                update={
                    "metadata": {
                        **doc.metadata,
                        "rerank_score": float(score)
                    }
                }
            )
            for doc, score in ranked[:self.top_n]
        ]


if __name__ == "__main__":

    model = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        device="cpu"
    )

    reranker = LocalCrossEncoderReranker(
        model=model,
        top_n=2
    )

    documents = [
        Document(
            page_content="Docker builds container images."
        ),
        Document(
            page_content="Kubernetes restarts failed containers."
        ),
        Document(
            page_content="Terraform provisions infrastructure."
        ),
        Document(
            page_content="Kubernetes replaces unhealthy pods."
        ),
        Document(
            page_content="Grafana visualizes metrics."
        )
    ]

    query = "How can I recover failed workloads?"

    results = reranker.compress_documents(
        documents=documents,
        query=query
    )

    for doc in results:
        print(
            f"[{doc.metadata['rerank_score']:.4f}] "
            f"{doc.page_content}"
        )
