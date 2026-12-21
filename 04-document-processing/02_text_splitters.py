from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

path = Path(__file__).parent / "data" / "example.txt"

documents = [
    Document(
        page_content=path.read_text(encoding="utf-8"),
        metadata={"source": str(path)}
    )
]

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    length_function=len,
    add_start_index=True
)

chunks = splitter.split_documents(documents)

print(f"Original documents: {len(documents)}")
print(f"Generated chunks: {len(chunks)}")

for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i + 1} ---")
    print(f"Length: {len(chunk.page_content)}")
    print(f"Content: {chunk.page_content}")
    print(f"Metadata: {chunk.metadata}")

"""
### Available splitters ###

# str -> list[str]
splitter.split_text(text)

# list[str] -> list[Document]
splitter.create_documents([text])

# list[Document] -> list[Document]
splitter.split_documents(documents)
"""
