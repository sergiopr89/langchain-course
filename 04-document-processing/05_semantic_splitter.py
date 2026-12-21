from pathlib import Path
from chonkie import SemanticChunker
from langchain_core.documents import Document

path = Path(__file__).parent / "data" / "example.txt"
text = path.read_text(encoding="utf-8")

chunker = SemanticChunker(
    embedding_model="minishlab/potion-base-32M",
    threshold=0.7,
    chunk_size=512
)

chunks = chunker.chunk(text)

documents = [
    Document(
        page_content=chunk.text,
        metadata={
            "source": str(path),
            "start_index": chunk.start_index,
            "end_index": chunk.end_index,
            "token_count": chunk.token_count
        }
    )
    for chunk in chunks
]

for i, doc in enumerate(documents):
    print(f"\n--- Chunk {i} ---")
    print(doc.page_content)
    print(doc.metadata)
