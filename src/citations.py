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
    retrieved_context: list[str]


def extract_citations(text: str) -> list[tuple[str, int]]:
    results = []

    sentences = re.split(r'(?<=[.!?])\s+', text)

    for sentence in sentences:
        markers = re.findall(r'\[(\d+)\]', sentence)
        for marker in markers:
            claim = re.sub(r'\[\d+\]', '', sentence).strip()
            results.append((claim, int(marker)))

    return results


def verify_citations_batch(
    claims: list[str],
    passages: list[str],
    client: Groq
) -> list[bool]:

    if len(claims) != len(passages):
        raise ValueError("Claims and passages must have equal lengths.")

    if not claims:
        return []

    items = [
        {
            "id": i,
            "claim": claim,
            "passage": passage
        }
        for i, (claim, passage) in enumerate(zip(claims, passages))
    ]

    prompt = f"""
    Determine whether each passage supports its corresponding claim.

    Evaluate every item independently.

    Return ONLY a JSON array:
    [
        {{"id": 0, "supported": true}},
        {{"id": 1, "supported": false}}
    ]

    Items:
    {json.dumps(items, indent=2)}
    """

    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    results = json.loads(response.choices[0].message.content)

    verdicts = {
        item["id"]: item["supported"]
        for item in results
    }

    if set(verdicts) != set(range(len(claims))):
        raise ValueError("Missing or invalid verification results.")

    if not all(type(v) is bool for v in verdicts.values()):
        raise ValueError("Invalid verdict type.")

    return [verdicts[i] for i in range(len(claims))]


def compute_citation_accuracy(citations: list[Citation]) -> float:
    """Return the fraction of citaitons verified as grounded"""

    if not citations:
        return 0.0
    return sum(citation.verified for citation in citations) / len(citations)
