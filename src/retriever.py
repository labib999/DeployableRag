from src.embeddings import embedding_model, collection

class BasicRetriever:
    def __init__(self, top_k=5):
        self.top_k = top_k

    def retrieve(self, query):
        #generate embedding for the query
        query_embeddings = embedding_model.encode([query]).tolist()

        #searching for similar result
        results = collection.query(
            query_embeddings = query_embeddings,
            n_results = self.top_k
        )

        documents = []
        for i in range(len(results["documents"][0])):
            documents.append({
                "text" : results["documents"][0][i],
                "metadata" : results["metadatas"][0][i]
            })
        return documents