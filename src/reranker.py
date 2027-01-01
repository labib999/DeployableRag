from sentence_transformers import CrossEncoder

class CrossEncoderReranker:

    def __init__(self, model_name = "cross-encoder/ms-marco-MiniLM-L6-v2", max_length=512):
        self.model = CrossEncoder(model_name, max_length=max_length)

    def rerank(self, query, documents, top_n=5):
        if not documents:
            return []

        pairs = [(query, document["text"]) for document in documents]
    
        scores = self.model.predict(pairs)
        ranked = []

        for document, score in zip(documents, scores):
            item = document.copy()
            item["rerank_score"] = float(score)
            ranked.append(item)
        return sorted(ranked, key=lambda item: item["rerank_score"], reverse = True)[:top_n]
        
        
