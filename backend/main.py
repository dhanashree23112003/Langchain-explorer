# main.py — FastAPI backend exposing /ask (POST) and /health (GET) endpoints.
# CORS is open to allow the local React dev server to connect.

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.generation.generator import answer

app = FastAPI(title="LangChain Explorer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str


@app.post("/ask")
def ask(request: QueryRequest) -> dict:
    """Accept a natural-language question and return an answer with citations."""
    return answer(request.query)


@app.get("/health")
def health() -> dict:
    """Liveness check."""
    return {"status": "ok"}
