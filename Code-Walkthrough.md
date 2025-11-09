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

```python
def load_documents_from_directory(directory_path):
    print("==== Loading documents from directory ====")
    documents = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            with open(os.path.join(directory_path, filename), "r", encoding="utf-8") as file:
                documents.append({"id": filename, "text": file.read()})
    return documents
```

### Function 2: split_text(text, chunk_size=1000, chunk_overlap=20)

* Creates an empty list called chunks.
* Starts reading text from the beginning (start = 0).
* Repeatedly slices the text into chunks of 1000 characters.
* Each new chunk overlaps the previous one by 20 characters to preserve context.
* Stops when the entire text has been split.
* Returns the list of text chunks.

```python
def split_text(text, chunk_size=1000, chunk_overlap=20):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks
```
To summarize `load_documents_from_directory()` Loads all .txt files into memory as dictionaries.
<br>`split_text()` → Breaks large text into smaller overlapping pieces for easier processing (like embedding or search).

## Step 5
This code ingests text files `from a folder` into `ChromaDB` — a vector database used for storing and searching document embeddings.
* Basically it loads .txt files 
* splits each file into smaller text chunks 
* Stores all chunks to chromaDB for later search or retrieval
```python
# ======================================================
# 5️⃣ Ingest Data into ChromaDB
# ======================================================
directory_path = "./company_docs"
documents = load_documents_from_directory(directory_path)
print(f"Loaded {len(documents)} documents")

chunked_documents = []
for doc in documents:
    chunks = split_text(doc["text"])
    print("==== Splitting docs into chunks ====")
    for i, chunk in enumerate(chunks):
        chunked_documents.append({"id": f"{doc['id']}_chunk{i+1}", "text": chunk})

print(f"Split documents into {len(chunked_documents)} chunks")

for doc in chunked_documents:
    print(f"==== Adding {doc['id']} to collection ====")
    collection.add(ids=[doc["id"]], documents=[doc["text"]])

print("✅ Data ingestion complete.")
```
* `directory_path = "./company_docs"` 
<br> → Sets the folder path containing `txt` files
* `documents = load_documents_from_directory(directory_path)` 
<br> → Loads all text files into a list of dictionaries like `{"id": "file1.txt", "text": "file content"}`
* Loop through each document and split the text into 1000 characters with small overlaps 9as defined earlier)
```python
for doc in documents:
    chunks = split_text(doc["text"])
```
* Gives each chunk an unique id, e.g `file1.txt_chunk3`
```python
{"id": f"{doc['id']}_chunk{i+1}", "text": chunk}
```
* Adds each chunk to the dictionary `chunked_documents.append(...)`
* Loop through each text chunks and adds into the `ChromaDB` collection.
* The embedding function (set earlier) automatically converts each chunk into a vector before storing.

