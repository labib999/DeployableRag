from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever as LangChainBM25
from langchain_core.documents import Document
from src.embeddings import collection, embedding_function
from src.ingest import ingest_pdf
from functools import lru_cache

@lru_cache(maxsize=1)
def get_chunks():
    return ingest_pdf("data/")

class HybridRetriever:
    def __init__(self, chunks=None):
        if chunks is None:
            chunks = get_chunks()
        #converting chunks to langchain document formate for bm25
        documents = [
            Document(page_content=c["text"], metadata=c["metadata"])
                     for c in chunks
        ]

        self.bm25_retriever = LangChainBM25.from_documents(documents)
        self.bm25_retriever.k = 5

        from langchain_community.vectorstores import Chroma
        vectorstore = Chroma(
            collection_name = collection.name,
            persist_directory="chroma_db",
            embedding_function = embedding_function
        )
        self.vector_retriever = vectorstore.as_retriever(
            search_kwargs={"k": 5}
        )

        self.ensemble = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[0.5,0.5]
        )

    def retriever(self, query, k=5):
        results = self.ensemble.invoke(query)
        return [
            {"text": doc.page_content, "metadata": doc.metadata}
            for doc in results[:k]
        ]

