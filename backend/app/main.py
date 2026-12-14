import asyncio
import asyncpg
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from google import genai
from pydantic import BaseModel, Field

from app.db import create_db_pool
from app.ingest import chunk_text, compute_hash, embed_query, embed_texts

load_dotenv()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question for the RAG system")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve")

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    grounded: bool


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

class IngestRequest(BaseModel):
    title: str = Field(..., min_length=1)
    source_url: str | None = None
    content: str = Field(..., min_length=20)


class IngestResponse(BaseModel):
    document_id: int
    title: str
    chunks_created: int

@app.post("/ingest", response_model=IngestResponse, status_code=201)
async def ingest_document(payload: IngestRequest, request: Request) -> IngestResponse:
    client: genai.Client = request.app.state.genai_client
    db_pool: asyncpg.Pool = request.app.state.db_pool

    content_hash = compute_hash(payload.content)
    chunks = chunk_text(payload.content)
    if not chunks:
        raise HTTPException(status_code=400, detail="Content produced no chunks")

    # 1. Generate 768-dim embeddings in a worker thread (non-blocking)
    try:
        embeddings = await asyncio.to_thread(embed_texts, client, chunks)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Embedding error: {exc}") from exc

    # 2. Insert document + all chunks atomically in one transaction
    async with db_pool.acquire() as conn:
        try:
            async with conn.transaction():
                doc_id = await conn.fetchval(
                    """
                    INSERT INTO documents (title, source_url, content_hash)
                    VALUES ($1, $2, $3)
                    RETURNING id
                    """,
                    payload.title,
                    payload.source_url,
                    content_hash,
                )

                rows = [
                    (doc_id, idx, chunk, emb)
                    for idx, (chunk, emb) in enumerate(zip(chunks, embeddings))
                ]
                await conn.executemany(
                    """
                    INSERT INTO chunks (document_id, chunk_index, content, embedding)
                    VALUES ($1, $2, $3, $4)
                    """,
                    rows,
                )
        except asyncpg.UniqueViolationError:
            raise HTTPException(status_code=409, detail="Document already ingested")

    return IngestResponse(
        document_id=doc_id,
        title=payload.title,
        chunks_created=len(chunks),
    )



@app.post("/query", response_model=QueryResponse)
async def query_docs(payload: QueryRequest, request: Request) -> QueryResponse:
    client: genai.Client = request.app.state.genai_client
    db_pool: asyncpg.Pool = request.app.state.db_pool

    # 1. Embed the user's question (non-blocking)
    try:
        query_embedding = await asyncio.to_thread(embed_query, client, payload.question)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Query embedding error: {exc}") from exc

    # 2. Retrieve top_k chunks by cosine distance (<=>)
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                d.title,
                d.source_url,
                c.chunk_index,
                c.content,
                1 - (c.embedding <=> $1) AS similarity
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            ORDER BY c.embedding <=> $1
            LIMIT $2
            """,
            query_embedding,
            payload.top_k,
        )

    if not rows:
        return QueryResponse(
            question=payload.question,
            answer="No documents are indexed yet.",
            sources=[],
            grounded=False,
        )

    # 3. Build grounded context block
    context_blocks = [
        f"Source: {row['title']} | Chunk {row['chunk_index']}\n{row['content']}"
        for row in rows
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a strict documentation assistant.
Answer the user's question using ONLY the provided context below.
If the context does not contain the answer, state that the indexed docs do not cover this, set grounded to false, and set sources to [].
Otherwise, answer concisely, set grounded to true, and list the exact source titles used in sources.

Context:
{context_text}

Question: {payload.question}"""

    # 4. Generate structured grounded response
    try:
        interaction = await asyncio.to_thread(
            client.interactions.create,
            model="gemini-3.5-flash-lite",
            input=prompt,
            response_format=QueryResponse.model_json_schema(),
        )
        return QueryResponse.model_validate_json(interaction.output_text)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc