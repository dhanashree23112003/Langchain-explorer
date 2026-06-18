# embedder.py — local sentence-transformer embeddings, no API calls, no cost

from sentence_transformers import SentenceTransformer

# Downloads once (~90MB) on first run, then cached locally forever
_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed(text: str) -> list[float]:
    """Convert a single text string into a 384-dimensional embedding vector."""
    vector = _model.encode(text, normalize_embeddings=True)
    return vector.tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts at once — significantly faster than calling embed() in a loop."""
    vectors = _model.encode(texts, normalize_embeddings=True, batch_size=32)
    return vectors.tolist()
