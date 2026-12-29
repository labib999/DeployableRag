import os
from dotenv import load_dotenv
from groq import Groq
from src.retriever import BasicRetriever

load_dotenv()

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
            model = "openai/gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}],
            temperature = 0.1
        )
        return response.choices[0].message.content
