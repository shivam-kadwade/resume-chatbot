import chromadb
from sentence_transformers import SentenceTransformer
import json

client = chromadb.Client(
    chromadb.config.Settings(
        persist_directory="./chroma_db"
    )
)

collection = client.get_or_create_collection(name="resume")

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("resume_chunks.json") as f:
    chunks = json.load(f)

texts = [c["text"] for c in chunks]
ids = [str(i) for i in range(len(texts))]
embeddings = model.encode(texts).tolist()

collection.add(
    documents=texts,
    embeddings=embeddings,
    ids=ids
)

client.persist()
print("✅ Resume embedded successfully")
