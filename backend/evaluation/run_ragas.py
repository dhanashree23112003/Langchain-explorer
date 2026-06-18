import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import sys
import os
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from datasets import Dataset
from ragas import evaluate
# Import pre-instantiated singletons from ragas.metrics — do NOT call them with ()
# ragas.metrics.collections exports MODULES named faithfulness etc. (not classes/instances)
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_community.embeddings import SentenceTransformerEmbeddings
from backend.generation.generator import answer
from dotenv import load_dotenv

load_dotenv()

_groq_llm = LangchainLLMWrapper(
    ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0,
    ),
    bypass_n=True,  # Groq does not support n > 1; send separate single calls instead
)

_local_emb = LangchainEmbeddingsWrapper(
    SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
)

# Assign LLM/embeddings to the pre-instantiated singletons
faithfulness.llm = _groq_llm
answer_relevancy.llm = _groq_llm
answer_relevancy.embeddings = _local_emb
context_precision.llm = _groq_llm

METRICS = [faithfulness, answer_relevancy, context_precision]


def run_evaluation(num_questions: int = 5) -> dict:
    """Load eval set, run questions through the full RAG pipeline, then score with RAGAS.
    Defaults to 5 questions to stay within Groq free-tier token limits.
    Pass num_questions=20 for the full set."""
    eval_path = Path(__file__).parent / "eval_set.json"
    with open(eval_path) as f:
        eval_set = json.load(f)

    subset = eval_set[:num_questions]
    print(f"Running evaluation on {len(subset)} questions...\n")
    results = []

    for i, item in enumerate(subset, 1):
        print(f"[{i}/{len(subset)}] {item['question'][:60]}...")
        try:
            result = answer(item["question"])
            results.append(
                {
                    "question": item["question"],
                    "answer": result["answer"],
                    "contexts": [c["preview"] for c in result["citations"]],
                    "ground_truth": item["ground_truth"],
                }
            )
        except Exception as e:
            print(f"  Error on question {i}: {e}")
            results.append(
                {
                    "question": item["question"],
                    "answer": f"Error: {e}",
                    "contexts": [""],
                    "ground_truth": item["ground_truth"],
                }
            )

    dataset = Dataset.from_list(results)
    print("\nScoring with RAGAS (using Groq LLM + local embeddings)...")

    scores = evaluate(dataset=dataset, metrics=METRICS)

    import math

    def _mean(vals):
        clean = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
        return sum(clean) / len(clean) if clean else float("nan")

    f_scores = scores["faithfulness"]
    ar_scores = scores["answer_relevancy"]
    cp_scores = scores["context_precision"]

    print("\n=== RAGAS Scores ===")
    print(f"Faithfulness:      {_mean(f_scores):.3f}  (per-sample: {[round(v,2) if v else None for v in f_scores]})")
    print(f"Answer Relevancy:  {_mean(ar_scores):.3f}  (per-sample: {[round(v,2) if v else None for v in ar_scores]})")
    print(f"Context Precision: {_mean(cp_scores):.3f}  (per-sample: {[round(v,2) if v else None for v in cp_scores]})")
    return scores


if __name__ == "__main__":
    # Default: 5 questions. Run with --full for all 20.
    n = 20 if "--full" in sys.argv else 5
    run_evaluation(num_questions=n)
