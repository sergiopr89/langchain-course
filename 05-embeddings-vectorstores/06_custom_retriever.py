from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun


class KeywordRetriever(BaseRetriever):
    documents: list[Document]
    k: int = 3

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:

        return [
            doc for doc in self.documents
            if query.lower() in doc.page_content.lower()
        ][:self.k]


retriever = KeywordRetriever(
    documents=[
        Document(page_content="Kubernetes orchestration"),
        Document(page_content="Docker containers"),
        Document(page_content="Kubernetes networking")
    ],
    k=2
)

print(retriever.invoke("Kubernetes"))
