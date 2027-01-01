from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.tokenized_corpus = self.tokenize_corpus(chunks)
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def tokenize_corpus(self, chunks):
        return [chunk["text"].lower().split() for chunk in chunks]

    def retrieve(self, query, k=5):
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = scores.argsort()[-k:][::-1]
        results = []

        for idx in top_indices:
            result = self.chunks[idx].copy()
            result["score"] = float(scores[idx])
            results.append(result)
        return results
