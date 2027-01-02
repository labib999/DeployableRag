from src.ingest import ingest_pdf
from src.embeddings import collection, embedding_function
from src.pipeline import RerankedRAGPipeline

# 1. Load documents
chunks = ingest_pdf("data/")

# 2. Initialize pipeline
pipeline = RerankedRAGPipeline(
    chunks,
    collection,
    embedding_function,
    candidate_count=20,
    top_n=5
)

# 3. Ask a question
question = "What is retrieval augmented generation?"

result = pipeline.query(question)

# 4. Print generated answer
print("\n========== ANSWER ==========")
print(result["answer"])

# 5. Print citation verification
print("\n========== CITATIONS ==========")

for citation in result["citations"]:
    print(f"Source: {citation.source_doc}")
    print(f"Page: {citation.page_number}")
    print(f"Verified: {citation.verified}")
    print("-" * 40)

# 6. Print accuracy
print("\n========== ACCURACY ==========")
print(f"{result['citation_accuracy']:.2%}")