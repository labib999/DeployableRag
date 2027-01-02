
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
import chromadb


# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


# LangChain adapter for SentenceTransformer
class SentenceTransformerAdapter(Embeddings):

    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        embeddings = self.model.encode(texts)
        return embeddings.tolist()

    def embed_query(self, text):
        embedding = self.model.encode([text])[0]
        return embedding.tolist()


# Create embedding interface for LangChain
embedding_function = SentenceTransformerAdapter(embedding_model)


# Initialize ChromaDB
chroma_client = chromadb.PersistentClient(path="chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")


# Generate embeddings manually
def generate_embeddings(texts):
    embedding = embedding_model.encode(texts)
    return embedding.tolist()


# Store chunks in ChromaDB
def store_chunks(chunks):
    if not chunks:
        raise ValueError("No chunks were produced. atleast add one pdf to data/")
    texts = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    embeddings = generate_embeddings(texts)

    collection.upsert(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB")
