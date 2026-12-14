import asyncio
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from google import genai
from pydantic import BaseModel, Field

from app.db import create_db_pool

load_dotenv()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question for the RAG system")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve")


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: create shared resources once
    client = genai.Client()
    db_pool = await create_db_pool()
    app.state.genai_client = client
    app.state.db_pool = db_pool
    print("Startup: Gemini client and Neon DB pool initialized")

    yield  # Server runs and handles requests while paused here

    # Shutdown: clean up resources cleanly
    client.close()
    await db_pool.close()
    print("Shutdown: Neon DB pool and Gemini client closed")

app = FastAPI(title="DevDocs RAG API", version="0.1.0", lifespan=lifespan)

@app.get("/health")
async def health_check(request: Request) -> dict[str, str]:
    try:
        async with request.app.state.db_pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return {"status": "ok", "database": "connected"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc


@app.post("/query", response_model=QueryResponse)
async def query_docs(payload: QueryRequest, request: Request) -> QueryResponse:
    client: genai.Client = request.app.state.genai_client

    try:
        interaction = await asyncio.to_thread(
            client.interactions.create,
            model="gemini-3.5-flash-lite",
            input=(
                f"Answer this developer question concisely: {payload.question}. "
                "Set sources to ['general-knowledge'] since no docs are indexed yet."
            ),
            response_format=QueryResponse.model_json_schema(),
        )
        return QueryResponse.model_validate_json(interaction.output_text)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc