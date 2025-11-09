Lets see step by step how to build a RAG application

## Step 1
* Import necessary libraries
* Load environment variables
* To work with llama model we need API endpoint
```python
import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

# ======================================================
# 1️⃣ Load Environment Variables
# ======================================================
load_dotenv()

OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434/v1")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "ollama")
```

## Step 2
→ `chroma_client = chromadb.PersistentClient(path="./chroma_db")`
* Creates a persistent ChromaDB client that stores data in the folder ./chroma_db.
* Ensures that stored embeddings and collections are saved between runs.

→ `ollama_ef = embedding_functions.OpenAIEmbeddingFunction(...)`
* Sets up an embedding function that uses an Ollama API endpoint.
* Uses the model "nomic-embed-text" to convert text into numerical embeddings.
* Needs OLLAMA_API_BASE and OLLAMA_API_KEY for authentication and connection.

→ `collection = chroma_client.get_or_create_collection(...)`
* Gets an existing ChromaDB collection named "my_docs", or creates it if it doesn’t exist.
* Associates this collection with the ollama_ef embedding function — meaning all documents added will be embedded using that model.
```python
# ======================================================
# 2️⃣ Initialize ChromaDB with Ollama Embeddings
# ======================================================
chroma_client = chromadb.PersistentClient(path="./chroma_db")

ollama_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_base=OLLAMA_API_BASE,
    api_key=OLLAMA_API_KEY,
    model_name="nomic-embed-text"  # Make sure you've pulled this in Ollama
)

collection = chroma_client.get_or_create_collection(
    name="my_docs",
    embedding_function=ollama_ef
)
```
## Step 3
→ `client = OpenAI(...)`
* Creates an OpenAI client object for making API calls.

→ `base_url=OLLAMA_API_BASE`
* Tells the client to connect to the Ollama API endpoint instead of OpenAI’s default API.
* Used when you’re running a local Ollama server (e.g., http://localhost:11434/v1).

→ `api_key=OLLAMA_API_KEY`
* Provides the API key (even if dummy for local setup) required for authentication.
```python
# ======================================================
# 3️⃣ Initialize Local Ollama Chat Client
# ======================================================
client = OpenAI(base_url=OLLAMA_API_BASE, api_key=OLLAMA_API_KEY)
```

## Step 4

### Function 1: load_documents_from_directory(directory_path)

* Creates an empty list called documents.
* Loops through all files in the given directory_path.
* Checks if a file ends with .txt (only text files are processed).
* Opens each .txt file in read mode ("r") with UTF-8 encoding.
* Reads the entire file content and stores it as a dictionary:
```python
{"id": filename, "text": file_content}
```
* Adds each dictionary to the documents list.
* Returns the full list of document dictionaries.
