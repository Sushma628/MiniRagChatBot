# 🧠 Mini RAG Chatbot using FastAPI + LangChain + Ollama

This project implements a Retrieval-Augmented Generation (RAG) chatbot that answers questions based on custom documents using local LLMs via Ollama.

---

## 🚀 Features

- Document-based Question Answering
- Local LLM (Gemma 2B via Ollama)
- Semantic Search using Embeddings
- FastAPI backend
- Simple frontend interface
- Context-grounded responses (no hallucination)

---

## ⚙️ Tech Stack

- **Backend**: FastAPI
- **LLM**: Gemma 2B (Ollama)
- **Embeddings**: nomic-embed-text (Ollama)
- **Vector DB**: Chroma
- **Frontend**: HTML + JS

---

## 🧠 Models Used

### 🔹 LLM: `gemma2:2b`
- Lightweight and fast local model
- Suitable for real-time responses
- Runs efficiently without GPU

### 🔹 Embedding Model: `nomic-embed-text`
- High-quality semantic embeddings
- Optimized for retrieval tasks
- Works locally with Ollama

---

## 📄 Document Processing

### 🔹 Chunking Strategy
Documents are split into fixed-size chunks:

- Chunk size: ~300 words
- Overlapping avoided for simplicity
- Ensures semantic coherence

```python
def split_text(text, chunk_size=300):

---

### 🔹 Retrieval Mechanism (ADD THIS)

```md
## 🔍 Retrieval Mechanism

The system uses a vector database (Chroma) to retrieve relevant document chunks using semantic similarity.

Top-k similar chunks are retrieved:

```python
docs = vectorstore.similarity_search(question, k=3)

---

### 🔹 Grounding Strategy (VERY IMPORTANT)

```md
## 🧠 Grounding Strategy

To prevent hallucination, the model is restricted to answer only from retrieved context.

This is enforced using prompt design:

```text
Answer ONLY using the provided context.
If the answer is not in the context, say "Not in documents".
---

## 🧪 Basic Evaluation of the RAG System

The system was evaluated on three key aspects:

### 🔹 1. Relevance of Retrieved Chunks
- Retrieved document chunks are generally relevant to the user query.
- Semantic search using embeddings ensures context alignment.
- In some cases, extra unrelated chunks are retrieved when `k` is high.

**Observation:**  
✔️ High relevance overall, with minor noise.

---

### 🔹 2. Presence of Hallucinations or Unsupported Claims
- The system enforces grounding by restricting answers to retrieved context.
- If relevant information is not found, it responds with:
  > "Not in documents"

- This prevents the model from generating unsupported or external information.

**Observation:**  
✔️ Very low hallucination due to strict prompt design.

---

### 🔹 3. Completeness and Clarity of Generated Answers
- Answers are clear and easy to understand.
- Some responses are concise and may omit additional details.
- Completeness depends on retrieved context quality.

**Observation:**  
⚠️ Clarity is good, but completeness can be improved with better prompt tuning.

---

## 📊 Summary of Findings

- The RAG system successfully retrieves relevant context and generates grounded responses.
- Hallucinations are minimized due to strict prompt constraints.
- Retrieval quality is strong but can include minor irrelevant chunks.
- Response completeness can be enhanced with improved prompt engineering and context selection.

---