import warnings
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

from pypdf import PdfReader

warnings.filterwarnings("ignore")


# ================= LLM =================
llm = ChatOllama(
    model="gemma2:2b",   # ✅ KEEPING GEMMA
    temperature=0,
    num_predict=120,     # 🔥 reduced for speed
    options={"num_ctx": 1024}  # 🔥 reduced context size
)


# ================= EMBEDDINGS =================
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# ================= PROMPT =================
prompt = PromptTemplate.from_template("""
You are a helpful assistant.

Answer clearly using the context below.
If answer is not present, say "Not in documents".

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
""")


# ================= VECTOR STORE =================
vectorstore = None


# ================= TEXT SPLITTER =================
def split_text(text, chunk_size=300):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        if len(chunk.strip()) > 50:
            chunks.append(chunk)

    return chunks


# ================= LOAD DOCUMENTS =================
def load_documents():
    path = Path("data/documents")

    if not path.exists():
        raise HTTPException(status_code=400, detail="data/documents folder not found")

    docs = []

    for f in path.glob("*"):
        text = ""

        if f.suffix.lower() == ".pdf":
            reader = PdfReader(str(f))
            for p in reader.pages:
                text += p.extract_text() or ""

        elif f.suffix.lower() == ".txt":
            text = f.read_text(encoding="utf-8", errors="ignore")

        else:
            continue

        # 🔥 Better chunking
        chunks = split_text(text)

        for chunk in chunks:
            docs.append(Document(
                page_content=chunk,
                metadata={"source": f.name}
            ))

    print(f"Loaded {len(docs)} chunks")  # debug

    return docs


# ================= RAG QUERY =================
def rag_query(question):
    global vectorstore

    if vectorstore is None:
        raise HTTPException(status_code=500, detail="Run /index first")

    # 🔥 slightly higher k for accuracy
    docs = vectorstore.similarity_search(question, k=3)

    if not docs:
        return {
            "answer": "No relevant information found.",
            "context": []
        }

    # 🔥 limit context (important for gemma speed)
    context = "\n".join(doc.page_content[:300] for doc in docs)

    try:
        response = llm.invoke(
            prompt.format(context=context, question=question)
        )

        answer = response.content if hasattr(response, "content") else response

    except Exception as e:
        answer = f"LLM error: {e}"

    return {
        "answer": answer,
        "context": [doc.page_content for doc in docs]
    }


# ================= FASTAPI =================
app = FastAPI()


# ================= FRONTEND =================
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse("static/index.html")


# ================= INDEX =================
@app.post("/index")
def index():
    global vectorstore

    docs = load_documents()

    vectorstore = Chroma.from_documents(
        docs,
        embedding=embeddings
    )

    return {"status": "indexed", "docs": len(docs)}


# ================= QUERY =================
@app.post("/query")
async def query(request: Request):
    data = await request.json()
    question = data.get("question", "").strip()

    if not question:
        raise HTTPException(status_code=400, detail="question required")

    return rag_query(question)


# ================= HEALTH =================
@app.get("/health")
def health():
    return {"ok": True}