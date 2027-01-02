import json
import os
import time
import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, Faithfulness

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY1"),
    base_url="https://api.groq.com/openai/v1",
)
evaluator_llm = llm_factory(
    os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    client=client,
    max_tokens=4096
)
evaluator_embeddings = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2"
)

RESULT_FILES = {
    "Basic RAG": "evals/results_basic.json",
    "Hybrid Search": "evals/results_hybrid.json",
    "Hybrid + Reranking": "evals/results_reranked.json",
    "Cited RAG": "evals/results_cited.json",
}

faithfulness = Faithfulness(llm=evaluator_llm)
context_precision = ContextPrecision(llm=evaluator_llm)
answer_relevancy = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)

def evaluate_pipeline(name, result_path):
    """Score one result file with the current RAGAS collections API."""
    with open(result_path, "r", encoding="utf-8") as file:
        results = json.load(file)
    totals = {"faithfulness": 0.0, "context_precision": 0.0, "answer_relevancy": 0.0}
    started = time.time()

    for item in results:
        inputs = {
            "user_input": item["question"],
            "response": item["answer"],
            "retrieved_contexts": [
                chunk["text"] if isinstance(chunk, dict) else chunk
                for chunk in item.get("retrieved_contexts", item.get("retrieved_chunks", []))
            ],
        }
        totals["faithfulness"] += faithfulness.score(**inputs).value
        totals["context_precision"] += context_precision.score(reference=item["reference_answer"], **inputs).value
        totals["answer_relevancy"] += answer_relevancy.score(user_input=item["question"], response=item["answer"]).value
    scores = {key: value / len(results) for key, value in totals.items()}
    scores.update({"pipeline": name, "eval_time_seconds": round(time.time() - started, 2)})
    if name == "Cited RAG":
        scores["citation_accuracy"] = sum(item["citation_accuracy"] for item in results) / len(results)
    print(f"Evaluated {name}")
    return scores


all_scores = [evaluate_pipeline(name, path) for name, path in RESULT_FILES.items()]

# Build DataFrame from all scores
df = pd.DataFrame(all_scores)
df = df.set_index("pipeline")

# Calculate improvement percentages over basic RAG
basic_scores = df.loc["Basic RAG"]
improvements = {}
for pipeline in ["Hybrid Search", "Hybrid + Reranking", "Cited RAG"]:
    row = df.loc[pipeline]
    imp = {}
    for metric in ["faithfulness", "context_precision", "answer_relevancy"]:
        if basic_scores[metric] > 0:
            pct = ((row[metric] - basic_scores[metric]) / basic_scores[metric]) * 100
            imp[metric] = f"{pct:+.1f}%"
        else:
            imp[metric] = "N/A"
    improvements[pipeline] = imp

# Print formatted summary to the console
print("\n" + "=" * 60)
print("BENCHMARK RESULTS")
print("=" * 60)
print(df.to_string())

print("\n\nIMPROVEMENT OVER BASIC RAG:")
for pipeline, imp in improvements.items():
    print(f"  {pipeline}:")
    for metric, value in imp.items():
        print(f"    {metric}: {value}")

# Generate markdown report
report_lines = [
    "# RAG Pipeline Benchmark Report\n",
    "## Metric Comparison\n",
    "| Pipeline | Faithfulness | Context Precision | Answer Relevancy | Citation Accuracy |",
    "|----------|-------------|-------------------|------------------|-------------------|",
]

for pipeline in ["Basic RAG", "Hybrid Search", "Hybrid + Reranking", "Cited RAG"]:
    row = df.loc[pipeline]
    faith = f"{row['faithfulness']:.4f}"
    ctx = f"{row['context_precision']:.4f}"
    rel = f"{row['answer_relevancy']:.4f}"
    cit_val = row.get("citation_accuracy")
    cit = f"{cit_val:.4f}" if cit_val is not None and pd.notna(cit_val) else "-"
    report_lines.append(f"| {pipeline} | {faith} | {ctx} | {rel} | {cit} |")

report_lines.append("\n## Improvement Over Basic RAG\n")
for pipeline, imp in improvements.items():
    parts = [f"{metric} {value}" for metric, value in imp.items()]
    report_lines.append(f"- **{pipeline}**: " + ", ".join(parts))

report_lines.append("\n## Latency Comparison\n")
report_lines.append("| Pipeline | Evaluation Time (s) |")
report_lines.append("|----------|--------------------:|")
for pipeline in ["Basic RAG", "Hybrid Search", "Hybrid + Reranking", "Cited RAG"]:
    row = df.loc[pipeline]
    report_lines.append(f"| {pipeline} | {row['eval_time_seconds']:.2f} |")

# Save the report to a markdown file
with open("evals/benchmark_report.md", "w") as f:
    f.write("\n".join(report_lines))

print("\n\nBenchmark report saved to evals/benchmark_report.md")
print("These are your resume metrics!")