
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingest import ingest_pdf
from src.embeddings import collection, embedding_function
from src.pipeline import RerankedRAGPipeline


def main():

    # Load evaluation questions
    with open(
        PROJECT_ROOT / "evals" / "test_set.json",
        "r",
        encoding="utf-8"
    ) as file:
        test_set = json.load(file)

    # Ingest documents
    print("Ingesting documents...")
    chunks = ingest_pdf("data/")

    # Initialize reranked pipeline
    pipeline = RerankedRAGPipeline(
        chunks,
        collection,
        embedding_function,
        candidate_count=20,
        top_n=5
    )

    results = []

    # Run evaluation
    for index, item in enumerate(test_set, start=1):

        result = pipeline.query(item["question"])

        results.append({
            "question": item["question"],
            "reference_answer": item["reference_answer"],
            "answer": result["answer"],
            "retrieved_contexts": [
                chunk["text"]
                for chunk in result["retrieved_chunks"]
            ],
            "rerank_scores": [
                chunk["rerank_score"]
                for chunk in result["retrieved_chunks"]
            ]
        })

        # Save after every question
        with open(
            PROJECT_ROOT / "evals" / "results_reranked.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(results, file, indent=2, ensure_ascii=False)

        print(f"Processed {index}/{len(test_set)}: {item['question'][:50]}...")

    print(
        f"\nCompleted {len(results)} questions. "
        "Results saved to evals/results_reranked.json"
    )


if __name__ == "__main__":
    main()
