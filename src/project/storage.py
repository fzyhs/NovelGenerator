import json
from datetime import datetime
from typing import Optional

import aiosqlite

from src.core.models import EmbeddingConfig, LLMConfig, NovelProject

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    topic TEXT,
    genre TEXT,
    num_chapters INTEGER,
    word_count_per_chapter INTEGER,
    created_at TEXT,
    updated_at TEXT,
    llm_config TEXT,
    embedding_config TEXT
);
"""


def _serialize_config(config) -> str:
    if isinstance(config, (LLMConfig, EmbeddingConfig)):
        return json.dumps(config.__dict__)
    return json.dumps(config)


def _deserialize_llm_config(data: str) -> LLMConfig:
    d = json.loads(data)
    return LLMConfig(**d)


def _deserialize_embedding_config(data: str) -> EmbeddingConfig:
    d = json.loads(data)
    return EmbeddingConfig(**d)


def _row_to_project(row) -> NovelProject:
    return NovelProject(
        id=row["id"],
        name=row["name"],
        topic=row["topic"],
        genre=row["genre"],
        num_chapters=row["num_chapters"],
        word_count_per_chapter=row["word_count_per_chapter"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        llm_config=_deserialize_llm_config(row["llm_config"]),
        embedding_config=_deserialize_embedding_config(row["embedding_config"]),
    )


class ProjectStorage:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._db: Optional[aiosqlite.Connection] = None

    async def init_db(self):
        self._db = await aiosqlite.connect(self.db_path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute(SCHEMA_SQL)
        await self._db.commit()

    async def save_project(self, project: NovelProject):
        await self._db.execute(
            """INSERT OR REPLACE INTO projects
            (id, name, topic, genre, num_chapters, word_count_per_chapter,
             created_at, updated_at, llm_config, embedding_config)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                project.id,
                project.name,
                project.topic,
                project.genre,
                project.num_chapters,
                project.word_count_per_chapter,
                project.created_at.isoformat(),
                project.updated_at.isoformat(),
                _serialize_config(project.llm_config),
                _serialize_config(project.embedding_config),
            ),
        )
        await self._db.commit()

    async def get_project(self, project_id: str) -> Optional[NovelProject]:
        cursor = await self._db.execute(
            "SELECT * FROM projects WHERE id = ?", (project_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return _row_to_project(row)

    async def list_projects(self) -> list[NovelProject]:
        cursor = await self._db.execute(
            "SELECT * FROM projects ORDER BY created_at DESC"
        )
        rows = await cursor.fetchall()
        return [_row_to_project(row) for row in rows]

    async def delete_project(self, project_id: str):
        await self._db.execute(
            "DELETE FROM projects WHERE id = ?", (project_id,)
        )
        await self._db.commit()

    async def close(self):
        if self._db is not None:
            await self._db.close()
            self._db = None
