<div align="center">

<img src="https://img.shields.io/badge/LangChain_Explorer-4F46E5?style=for-the-badge&logoColor=white" alt="LangChain Explorer"/>

# LangChain Explorer

**Ask anything about the LangChain codebase. Get answers with proof.**

*Search across 2,130 chunks of source code, commit history, and documentation*

[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev)
[![Groq](https://img.shields.io/badge/Groq_LLaMA_3.3_70B-F55036?style=flat-square&logoColor=white)](https://groq.com)
[![Supabase](https://img.shields.io/badge/Supabase_pgvector-3ECF8E?style=flat-square&logo=supabase&logoColor=white)](https://supabase.com)
[![Cost](https://img.shields.io/badge/Total_Cost-$0.00-brightgreen?style=flat-square)](.)

</div>

---

## What problem does this solve?

Engineers working with LangChain spend hours digging through GitHub to answer questions like:

> *"Why was this designed this way?"*  
> *"Where does this logic actually live?"*  
> *"What changed between versions and why?"*

GitHub search finds files. This finds **answers** — traced back to the exact function, commit, or doc section that explains it.

---

## Demo

| Query | What the agent does |
|---|---|
| *"Why was LCEL introduced?"* | Finds the PR, the commit message explaining the reasoning, and the migration doc |
| *"Where is the retry logic?"* | Returns `RetryOutputParser` in `output_parsers/retry.py` with the exact function |
| *"How does the AgentExecutor work?"* | Pulls relevant code, architectural docs, and the commit that introduced it |
| *"What does `_call_with_config` do?"* | Explains the callback and config merging logic with source citation |

---

## Architecture

```
User query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  RETRIEVAL PIPELINE                                 │
│                                                     │
│  1. HyDE        generate a hypothetical answer      │
│                 to improve semantic recall          │
│                 ↓                                   │
│  2. Hybrid      dense (pgvector cosine similarity)  │
│     Search    + sparse (BM25 keyword matching)      │
│                 merged via Reciprocal Rank Fusion   │
│                 ↓                                   │
│  3. Reranker    cross-encoder scores top 20         │
│                 selects best 5 candidates           │
│                 ↓                                   │
│  4. Parent      fetch full file/doc context         │
│     Fetch       (child chunks search, parents read) │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  GENERATION                                         │
│  Groq LLaMA 3.3 70B                                 │
│  temperature 0.1  ·  grounded on retrieved context  │
│  answer + color-coded citations                     │
└─────────────────────────────────────────────────────┘
```

**Corpus: 2,130 chunks**

| Source | Chunking method | Count |
|---|---|---|
| Python source files | Tree-sitter (by function/class) | ~600 |
| Git commit history | One chunk per commit | ~400 |
| Markdown docs | Heading-based semantic split | ~300 |
| Unit tests | Tree-sitter (by test function) | ~830 |

Parent-child architecture: small child chunks (100 tokens) for precise vector search, full parent files returned to the LLM for rich context.

---

## Stack

| Component | Tool | Why |
|---|---|---|
| LLM | Groq LLaMA 3.3 70B | Fastest inference, free tier |
| Embeddings | `all-MiniLM-L6-v2` | Runs locally, no API cost |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Runs locally, no API cost |
| Vector DB | Supabase pgvector | Free tier, same DB as parent store |
| Backend | FastAPI | Lightweight, async |
| Frontend | React + Vite | Fast dev, clean UI |

> **Total monthly cost: $0.00**  
> Embeddings and reranker run locally. All hosted services use free tiers.

---

## RAG concepts implemented

```
├── Parent-child chunking       small chunks for search, large chunks for context
├── Tree-sitter code splitting  splits by function, not by token count
├── HyDE                        query → hypothetical answer → better semantic match
├── Hybrid search               dense + sparse merged via Reciprocal Rank Fusion
├── Cross-encoder reranking     two-stage retrieval: fast broad then slow precise
└── RAGAS evaluation            faithfulness · answer relevancy · context precision
```

---

## Project structure

```
langchain-explorer/
├── backend/
│   ├── main.py                   FastAPI app  (/ask  /health)
│   ├── ingest/
│   │   ├── loader.py             clone + enumerate LangChain repo files
│   │   ├── chunker.py            Tree-sitter code + heading-based markdown
│   │   ├── embedder.py           local sentence-transformers
│   │   ├── store.py              parent + child chunks → Supabase
│   │   └── run_ingestion.py      ingestion entry point
│   ├── retrieval/
│   │   ├── hyde.py               HyDE query rewriting via Groq
│   │   ├── search.py             dense + sparse + RRF merge
│   │   ├── reranker.py           cross-encoder reranking
│   │   └── pipeline.py           full retrieval chain
│   ├── generation/
│   │   └── generator.py          Groq generation with retrieved context
│   └── evaluation/
│       ├── eval_set.json         20 labeled Q&A pairs
│       └── run_ragas.py          RAGAS evaluation script
└── frontend/
    └── src/
        ├── App.jsx
        ├── App.css               full design system (CSS custom properties)
        └── components/
            ├── Header.jsx
            ├── SearchBar.jsx
            ├── AnswerCard.jsx    markdown + syntax-highlighted code blocks
            ├── CitationCard.jsx  color-coded by source type
            ├── CitationList.jsx
            └── Footer.jsx
```

---

## Setup

### 1. Get free accounts

**Groq** → [console.groq.com](https://console.groq.com) · sign up with Google · copy API key · no credit card

**Supabase** → [supabase.com](https://supabase.com) · sign up with GitHub · create project · copy URL and anon key · no credit card

### 2. Configure environment

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_key_here
SUPABASE_URL=https://yourproject.supabase.co
SUPABASE_KEY=your_supabase_publishable_key
```

### 3. Create Supabase tables

Run in your Supabase SQL editor (Dashboard → SQL Editor):

```sql
create extension if not exists vector;

create table child_chunks (
  id          uuid primary key default gen_random_uuid(),
  parent_id   uuid not null,
  content     text not null,
  embedding   vector(384),
  source_type text not null,
  file_path   text,
  function_name text,
  commit_hash text,
  author      text,
  date        text,
  namespace   text,
  created_at  timestamp default now()
);

create table parent_chunks (
  id          uuid primary key default gen_random_uuid(),
  content     text not null,
  source_type text not null,
  file_path   text,
  metadata    jsonb,
  created_at  timestamp default now()
);

create index on child_chunks
  using ivfflat (embedding vector_cosine_ops)
  with (lists = 100);
```

```sql
create or replace function match_chunks(
  query_embedding vector(384),
  match_count     int default 20
)
returns table (
  id uuid, content text, source_type text,
  file_path text, function_name text, parent_id uuid, similarity float
)
language sql stable as $$
  select id, content, source_type, file_path, function_name, parent_id,
    1 - (embedding <=> query_embedding) as similarity
  from child_chunks
  order by embedding <=> query_embedding
  limit match_count;
$$;
```

### 4. Install and run

```bash
# Backend
pip install -r backend/requirements.txt

# Run ingestion (one time, ~15 minutes)
python backend/ingest/run_ingestion.py --test   # test on 3 files first
python backend/ingest/run_ingestion.py          # full run

# Start backend
uvicorn backend.main:app --reload --port 8000

# Frontend (new terminal)
cd frontend && npm install && npm run dev
```

Open **http://localhost:5173**

---

## Evaluation

```bash
python -m backend.evaluation.run_ragas          # 5 questions (default)
python -m backend.evaluation.run_ragas --full   # all 20 questions
```

Reports three RAGAS metrics:

- **Faithfulness** — did the answer come from the retrieved context or did the LLM hallucinate?
- **Answer Relevancy** — did the answer actually address the question?
- **Context Precision** — did retrieval fetch the right chunks?

---

## Notes

- Groq free tier: 100k tokens/day. Each query uses ~2–4k tokens.
- Supabase free tier pauses after 7 days of inactivity. First query after a pause may be slow.
- Embedding model (~90MB) and reranker (~80MB) download once on first run and are cached locally.

---

<div align="center">

Built with Groq · pgvector · sentence-transformers · RAGAS

</div>