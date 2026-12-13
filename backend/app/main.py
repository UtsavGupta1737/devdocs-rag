from collections.abc import AsyncGenerator
from contextlib import  asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from google import genai

from app.db import create_db_pool

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    load_dotenv()
    app.state.genai_client = genai.Client()
    app.state.db_pool = await create_db_pool()
    try:
        yield
    finally:
        await app.state.db_pool.close()
        app.state.genai_client.close()


app = FastAPI(
    title="DevDoc RAG API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check(request: Request) -> dict[str, str]:
    client_ready = hasattr(request.app.state, "genai_client")
    db_ok = False

    async with request.app.state.db_pool.acquire() as conn:
        result = await conn.fetchval("SELECT 1;")
        db_ok = result == 1

    return {
        "status": "ok" if (client_ready and db_ok) else "degrade",
        "database": "Database Connected" if db_ok else "error",
        "domain": "developer_api_docs",
    }
