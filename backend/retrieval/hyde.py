# hyde.py — HyDE (Hypothetical Document Embeddings): generate a fake answer first,
# then embed that instead of the short user query.
# A long, detailed fake answer matches real long documents much better than a short query.

import os
import time
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_hypothetical_answer(query: str) -> str:
    """Generate a detailed hypothetical answer to use as the embedding query.
    Retries once after 60 seconds if Groq returns a 429 rate-limit error."""
    prompt = f"""You are a LangChain codebase expert.
Write a detailed technical answer to this question as if you were reading from the LangChain source code or documentation.
Be specific. Include function names, module paths, and technical details.
Do not say you don't know. Just write what a correct answer would look like.

Question: {query}

Detailed answer:"""

    for attempt in range(2):
        try:
            response = _client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.3,
            )
            return response.choices[0].message.content
        except Exception as e:
            if "429" in str(e) and attempt == 0:
                print("  [hyde] Rate limit hit, waiting 60s before retry...")
                time.sleep(60)
                continue
            print(f"  [hyde] Error generating hypothetical answer: {e}")
            return query  # fall back to original query

    return query
