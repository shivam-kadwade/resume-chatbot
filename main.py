from fastapi import FastAPI
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
import os

app = FastAPI()

# Load once at startup
client = chromadb.Client(
    chromadb.config.Settings(
        persist_directory="./chroma_db"
    )
)
collection = client.get_collection("resume")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

class Question(BaseModel):
    question: str

@app.post("/chat")
def chat(q: Question):
    query_embedding = embedder.encode(q.question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    context = "\n".join(results["documents"][0])

    prompt = f"""
You are a chatbot that answers questions about my resume.
Use ONLY the information below.
If the answer is not present, say you don't have that information.

Resume:
{context}

Question:
{q.question}
"""

    completion = groq.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}]
    )

    return {"answer": completion.choices[0].message.content}
