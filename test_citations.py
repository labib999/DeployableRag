import json
from src.citations import compute_citation_accuracy
from src.pipeline import CitedRAGPipeline

# Create the cited benchmark file required by the RAGAS step.
with open("evals/test_set.json", "r", encoding="utf-8") as file:
    test_set = json.load(file)

pipeline = CitedRAGPipeline()
results = []
for item in test_set:
    result = pipeline.query(item["question"])
    results.append({
        "question": item["question"],
        "reference_answer": item["reference_answer"],
        "answer": result.answer,
        "retrieved_contexts": result.retrieved_contexts,
        "citation_accuracy": compute_citation_accuracy(result.citations),
    })
    print(f"Processed: {item['question'][:50]}...")

with open("evals/results_cited.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=2)

print(f"Completed {len(results)} questions. Results saved to evals/results_cited.json")