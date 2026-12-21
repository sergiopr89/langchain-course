from langchain_text_splitters import TokenTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter 

text = """
Kubernetes orchestrates containerized applications.
Docker provides containerization capabilities.
Terraform enables infrastructure as code.
Prometheus collects and stores metrics.
Grafana provides visualization and dashboards.
"""

splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=20,
    chunk_overlap=5
)

chunks = splitter.split_text(text)

print("Text Splitter")
print("-------------")
for i, chunk in enumerate(chunks):
    print(f"Chunk {i}: {repr(chunk)}")
print("-------------")


splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=20,
    chunk_overlap=5
)

chunks = splitter.split_text(text)

print("Recursive Character Text Splitter")
print("-------------")
for i, chunk in enumerate(chunks):
    print(f"Chunk {i}: {repr(chunk)}")
print("-------------")
