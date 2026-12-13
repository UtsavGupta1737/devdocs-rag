import os

import asyncpg
from pgvector.asyncpg import register_vector

async def create_db_pool() -> asyncpg.Pool:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE URL is not set in .env")

    return await asyncpg.create_pool(
        dsn=database_url,
        min_size=1,
        max_size=5,
        init=register_vector,
    )