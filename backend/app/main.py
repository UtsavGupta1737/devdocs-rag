from collections.abc import AsyncIterator
from contextlib import  asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from google import genai

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    load_dotenv()
    app.state.genai_client = genai.Client()
    try:
        yield
    finally:
        app.state.genai.close()


app = FastAPI(
    title="DevDoc RAG API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check(request: Request) -> dict[str, str]:
    client_ready = hasattr(request.app.state, "genai_client")
    return {
        "status": "ok" if client_ready else "degrade",
        "domain": "developer_api_docs",
    }
