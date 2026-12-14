import asyncio
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from google import genai
from pydantic import BaseModel, Field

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
    app.state.genai_client = client
    print("Startup: Gemini client initialized")

    yield  # Server runs and handles requests while paused here

    # Shutdown: clean up resources cleanly
    client.close()
    print("Shutdown: Gemini client closed")


app = FastAPI(title="DevDocs RAG API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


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