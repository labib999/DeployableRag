
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import os
from dotenv import load_dotenv
from groq import Groq

from src.ingest import ingest_pdf
from src.embeddings import collection, embedding_function
from src.pipeline import BasicRAGPipeline, HybridRAGPipeline


def main():
    load_dotenv(PROJECT_ROOT / ".env", override=True)

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY missing from .env")

    client = Groq(api_key=api_key)

    print("Ingesting documents...")
    chunks = ingest_pdf("data/")

    with open(
        PROJECT_ROOT / "evals" / "test_set.json",
        "r",
        encoding="utf-8"
    ) as f:
        test_set = json.load(f)

    #Basic RAG
    print("\nRunning Basic RAG...")
    basic_results = []
    basic_pipeline = BasicRAGPipeline(collection, embedding_function, client)

    for item in test_set:
        result = basic_pipeline.query(item["question"])

        basic_results.append({
            "question": item["question"],
            "answer": result["answer"],
            "retrieved_chunks": [
                c["text"][:200]
                for c in result["retrieved_chunks"]
            ]
        })

        print(f"Done: {item['question'][:50]}...")

    with open(
        PROJECT_ROOT / "evals" / "results_basic.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(basic_results, f, indent=2, ensure_ascii=False)

    # Hybrid RAG
    print("\nRunning Hybrid RAG...")

    hybrid_pipeline = HybridRAGPipeline(
        chunks,
        collection,
        embedding_function,
        client
    )

    hybrid_results = []

    for item in test_set:
        result = hybrid_pipeline.query(item["question"])

        hybrid_results.append({
            "question": item["question"],
            "answer": result["answer"],
            "retrieved_chunks": [
                c["text"][:200]
                for c in result["retrieved_chunks"]
            ]
        })

        print(f"Done: {item['question'][:50]}...")

    with open(
        PROJECT_ROOT / "evals" / "results_hybrid.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(hybrid_results, f, indent=2, ensure_ascii=False)

    print("\nBenchmark complete!")


if __name__ == "__main__":
    main()
