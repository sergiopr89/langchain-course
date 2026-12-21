from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter 


text = """
# Kubernetes

## Networking

Services expose applications within a cluster.

## Storage

Persistent Volumes provide durable storage.

# Docker

## Images

Images are immutable application templates.
"""

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "topic"),
        ("##", "section")
    ],
    strip_headers=True
)

documents = splitter.split_text(text)

for doc in documents:
    print(doc.page_content)
    print(doc.metadata)
    print("---")

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = recursive_splitter.split_documents(documents)

print("Recursive Character Text Splitter")
print("-------------")
for i, chunk in enumerate(chunks):
    print(f"Chunk {i}: {repr(chunk)}")
print("-------------")
