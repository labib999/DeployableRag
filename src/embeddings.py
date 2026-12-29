from sentence_transformers import SentenceTransformer
import chromadb

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chroma_client = chromadb.PersistentClient(path="chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")

def generate_embeddings(texts):
    embedding = embedding_model.encode(texts)
    return embedding.tolist()

def store_chunks(chunks):
    texts = [chunks["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    embeddings = generate_embeddings(texts)

    collection.upsert(
        documents = texts,
        embeddings = embeddings,
        metadatas=metadatas,
        ids=ids
    )
    print(f"Stored {len(chunks)} chunks in ChormaDB")