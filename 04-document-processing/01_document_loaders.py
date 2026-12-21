from pathlib import Path
from langchain_core.documents import Document


def load_text(path: Path) -> list[Document]:
    return [
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": str(path)}
        )
    ]


path = Path(__file__).parent / "data" / "example.txt"

documents = load_text(path)

for doc in documents:
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)
