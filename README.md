# DevDocs RAG

A grounded Retrieval-Augmented Generation (RAG) backend and web application for querying developer documentation with citations.

## Tech Stack
- **Backend:** Python, FastAPI, Pydantic, `uv`
- **AI / Embeddings:** Google GenAI SDK (`gemini-3.5-flash-lite`)
- **Database:** PostgreSQL + `pgvector` *(in progress)*
- **Frontend:** React *(planned)*

## Local Setup (Backend)
```bash
cd backend
cp .env.example .env   # Add your GEMINI_API_KEY
uv sync
uv run fastapi dev app/main.py