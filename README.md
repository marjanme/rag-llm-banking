# NLB banking RAG chatbot

A retrieval-augmented generation (rag) chatbot built for banking purposes, combining ollama's llama 2 model with a chromadb powered knowledge base.
The chatbot answers only from the provided banking knowledge base and avoids guessing, ensuring reliable and context-bound responses.

## Features

- Two modes:
  - RAG mode -> retrieves relevant banking documents before answering (`gui.py`)
  - Plain LLM mode -> direct llama 2 chat without retrieval (`gui_plain_llama2_chat.py`)
- Persistent vector database using ChromaDB
- SentenceTransformer embeddings (`all-MiniLM-L6-v2`) for semantic search
- Context constrained answering: if the answer is not in the retrieved context, it replies exactly with
  `I don't know.`
- Banking specific document ingestion with metadata for future filtering


## Example queries

1. `What documents do I need to open a personal account at NLB?`
2. `How long does the processing of opening an account take?`
3. `What are the interest payout options for savings accounts at NLB?`

## How it works

1. User enters a query in the ui
2. Retriever searches the chromadb vector store for semantically similar documents
3. Generator passes the query and retrieved context to the llama 2 model via ollama
4. The model responds only if the answer is in the provided context
5. If the answer is not found, it returns `I don't know.`
