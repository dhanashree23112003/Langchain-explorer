# generator.py — final generation step: calls Groq LLaMA 3.3 70B with retrieved context
# and returns a grounded answer with citations. Temperature 0.1 keeps answers factual.

import os
import time
from groq import Groq
from backend.retrieval.pipeline import retrieve
from dotenv import load_dotenv

load_dotenv()
_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

_SYSTEM_PROMPT = """You are a LangChain codebase expert.
Answer questions using ONLY the provided context from the LangChain source code.
Be specific: mention function names, file paths, and technical details from the context.
If the context does not contain enough information to answer, say so clearly.
Never make up or invent information not present in the context."""


def answer(query: str) -> dict:
    """Run the full RAG pipeline and return an answer with citations.
    Retries once after 60 seconds on Groq 429 rate-limit errors."""
    retrieval_result = retrieve(query)
    # Truncate each parent context to 1500 chars to stay within Groq's TPM limit
    truncated = [c[:1500] for c in retrieval_result["contexts"]]
    context = "\n\n---\n\n".join(truncated)

    if not context.strip():
        return {
            "answer": "No relevant context was found in the LangChain codebase for this query.",
            "citations": retrieval_result["citations"],
            "query": query,
        }

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context from LangChain codebase:\n{context}\n\nQuestion: {query}\n\nAnswer with specific details and cite the sources provided.",
        },
    ]

    for attempt in range(2):
        try:
            response = _client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                max_tokens=800,
                temperature=0.1,
            )
            return {
                "answer": response.choices[0].message.content,
                "citations": retrieval_result["citations"],
                "query": query,
            }
        except Exception as e:
            if "429" in str(e) and attempt == 0:
                print("  [generator] Rate limit hit, waiting 60s before retry...")
                time.sleep(60)
                continue
            print(f"  [generator] Error calling Groq: {e}")
            return {
                "answer": f"Error generating answer: {e}",
                "citations": retrieval_result["citations"],
                "query": query,
            }

    return {
        "answer": "Failed to generate answer after retry.",
        "citations": retrieval_result["citations"],
        "query": query,
    }
