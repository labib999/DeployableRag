import os
import re
from groq import Groq
from pydantic import BaseModel
import json

MODEL_ID = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

class Citation(BaseModel):
    """link one generated claim to a source page"""
    source_doc: str
    page_number: int
    passage : str
    verified : bool = False


class CitationResponse(BaseModel):
    """Return the answer, citations and contexts used."""
    answer: str
    citations: list[Citation]
    retrieved_contexts: list[str]


def extract_citations(text: str) -> list[tuple[str, int]]:
    results = []

    sentences = re.split(r'(?<=[.!?])\s+', text)

    for sentence in sentences:
        markers = re.findall(r'\[(\d+)\]', sentence)
        for marker in markers:
            claim = re.sub(r'\[\d+\]', '', sentence).strip()
            results.append((claim, int(marker)))

    return results


def verify_citation(claim: str, passage: str, client: Groq) -> bool:
    """Ask a deterministic judge whether a passage supports a claim."""
    prompt = f"""Does the source passage support the claim?

Claim: {claim}

Source passage: {passage}

Answer with only yes or no."""
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip().lower().startswith("yes")


def compute_citation_accuracy(citations: list[Citation]) -> float:
    """Return the fraction of citations verified as grounded."""
    if not citations:
        return 0.0
    return sum(citation.verified for citation in citations) / len(citations)
