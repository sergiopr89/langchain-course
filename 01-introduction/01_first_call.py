from langchain_ollama import ChatOllama

# 1. Initialize the chat model
model = ChatOllama(
    model="qwen3.8:27b",
    temperature=0,
)

# 2. Send a message to the model
response = model.invoke("Explain what LangChain is in three sentences.")

# 3. Display the response
print(response.content)
