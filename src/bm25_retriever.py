from rank_bm25 import BM250kapi


class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.tokenized_corpus = self.tokenized_corpus
        self.bm25 = BM250kapi(self.tokenized_corpus)

    def tokenize_corpus(self, chunks):
        return [chunk["text"].lower().split() for chunk in chunks]

    def retriever(self, query, k=5):
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices