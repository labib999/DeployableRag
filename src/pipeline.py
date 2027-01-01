import os
from dotenv import load_dotenv
from groq import Groq
from src.retriever import BasicRetriever
from src.reranker import CrossEncoderReranker

load_dotenv()
MODEL_ID = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

class BasicRAGPipeline:
    """Full retrivation chain: query -> retriever -> formate prompt -> call Groq -> answer"""

    def __init__(self):
        self.retriever = BasicRetriever(top_k=5)
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def format_prompt(self, question, context_chunks):
        """Building a prompt that groupnds the llm in retrieved context"""

        context = "\n\n".join(
            [f"Source: {chunk['metadata']['source']}, Page {chunk['metadata']['page']}\n{chunk['text']}"
             for chunk in context_chunks]
        )
        prompt = f"""Answe teh following question based ONLY on the Provided context.
IF the context doesn't contain enough information, say so.
Context:
{context}

Question: {question}
       
Answer:"""
        return prompt
    def query(self, question):
        chunks = self.retriever.retrieve(question)

        prompt = self.format_prompt(question, chunks)

        response = self.client.chat.completions.create(
            model = MODEL_ID,
            messages=[{"role": "user", "content": prompt}],
            temperature = 0.1
        )
        return {
            "answer": response.choices[0].message.content,
            "retrieved_chunks": chunks 
        }

from src.hybrid_retriever import HybridRetriever

class HybridRAGPipeline:
    def __init__(self, chunks, chroma_collection, embedding_function, llm_client):
        self.retriever = HybridRetriever(chunks, chroma_collection, embedding_function)
        self.llm_client = llm_client

    def query(self, question):
        retreived = self.retriever.retriever(question, k=5)

        context = "\n\n".join([chunk["text"] for chunk in retreived])

        prompt = f"""Answer the following quesiton based ONLY on the provied context.
if the context does not contain enough information, say so.
        
Context:
{context}
        
Quesiton: {question}
        
Answer:"""

        response = self.llm_client.chat.completions.create(
            model=MODEL_ID,
            messages=[{"role": "user", "content": prompt}],
            temperature = 0.1
        )

        return {
            "answer": response.choices[0].message.content,
            "retrieved_chunks": retreived
        }


class RerankedRAGPipeline:
    def __init__(self, chunks, chroma_collection, embedding_function, candidate_count=20, top_n=5):
        self.retriever = HybridRetriever(chunks, chroma_collection, embedding_function)
        self.reranker = CrossEncoderReranker()
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.candidate_count = candidate_count
        self.top_n = top_n

    def retrieve(self, question):
        candidates = self.retriever.retriever(question, k = self.candidate_count)
        return self.reranker.rerank(question, candidates, top_n=self.top_n)

    def query(self, question):
        chunks = self.retrieve(question)
        context = "\n\n".join(chunk["text"] for chunk in chunks)

        prompt = f"""Answer using only the context below.
If the context is insufficient, say so.

Context:
{context}

Question: {question}

Answer:"""
        response = self.client.chat.completions.create(
            model = MODEL_ID,
            messages = [{"role": "user", "content": prompt}],
            temperature=0
        )
        return {
            "answer": response.choices[0].message.content, "retrieved_chunks": chunks
        }
