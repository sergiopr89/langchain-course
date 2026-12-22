
from operator import itemgetter
from typing import Sequence

from pydantic import ConfigDict, Field
from sentence_transformers import CrossEncoder

from langchain_core.documents import (
    Document,
    BaseDocumentCompressor
)
from langchain_core.callbacks import Callbacks
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)
from langchain_ollama import (
    ChatOllama,
    OllamaEmbeddings
)
from langchain_qdrant import (
    QdrantVectorStore,
    FastEmbedSparse,
    RetrievalMode
)


# 1. Reranker implementation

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


# 2. Embedding models

dense_embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)


# 3. Hybrid retriever

vector_store = QdrantVectorStore.from_existing_collection(
    embedding=dense_embeddings,
    sparse_embedding=sparse_embeddings,
    url="http://localhost:6333",
    collection_name="langcourse_hybrid",
    retrieval_mode=RetrievalMode.HYBRID,
    vector_name="dense",
    sparse_vector_name="sparse"
)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 10}
)


# 4. Cross-Encoder reranker

cross_encoder = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)

reranker = LocalCrossEncoderReranker(
    model=cross_encoder,
    top_n=3,
    batch_size=16
)


# 5. Generation model

model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Answer using only the provided context.
Cite sources using their identifiers.
If the context is insufficient, say you do not know.

Context:
{context}"""
    ),
    ("human", "{question}")
])


# 6. Auxiliary functions

def rerank(data):
    return reranker.compress_documents(
        documents=data["candidates"],
        query=data["question"]
    )


def format_docs(docs):
    return "\n\n".join(
        f"[{i}] {doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )


# 7. LCEL pipeline

chain = (
    {
        "question": RunnablePassthrough(),
        "candidates": retriever
    }

    | RunnablePassthrough.assign(
        documents=RunnableLambda(rerank)
    )

    | RunnablePassthrough.assign(
        context=(
            RunnableLambda(itemgetter("documents"))
            | format_docs
        )
    )

    | RunnablePassthrough.assign(
        answer=prompt | model | StrOutputParser()
    )
)


# 8. Interactive execution

while True:
    question = input("\nQuestion: ")

    if question.lower() in ("exit", "quit"):
        break

    result = chain.invoke(question)

    print("\n--- HYBRID RETRIEVAL ---")

    for i, doc in enumerate(
        result["candidates"], start=1
    ):
        print(f"{i}. {doc.page_content}")

    print("\n--- RERANKED DOCUMENTS ---")

    for i, doc in enumerate(
        result["documents"], start=1
    ):
        score = doc.metadata["rerank_score"]

        print(
            f"{i}. [{score:.4f}] "
            f"{doc.page_content}"
        )

    print("\n--- ANSWER ---")
    print(result["answer"])
