import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.core.models import (
    EmbeddingConfig,
    LLMConfig,
    NovelProject,
)
from src.project.storage import ProjectStorage


class ProjectManager:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self._storage: Optional[ProjectStorage] = None
        self._initialized = False

    def _check_initialized(self) -> None:
        """检查是否已初始化，未初始化则抛出明确异常"""
        if not self._initialized or self._storage is None:
            raise RuntimeError("ProjectManager 未初始化，请先调用 await manager.init()")

    async def init(self):
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        db_path = str(Path(self.data_dir) / "projects.db")
        self._storage = ProjectStorage(db_path)
        await self._storage.init_db()
        self._initialized = True

    async def create_project(
        self,
        name: str,
        topic: str,
        genre: str,
        num_chapters: int,
        word_count_per_chapter: int,
        llm_config: LLMConfig,
        embedding_config: EmbeddingConfig,
    ) -> NovelProject:
        self._check_initialized()
        now = datetime.now()
        project = NovelProject(
            id=str(uuid.uuid4()),
            name=name,
            topic=topic,
            genre=genre,
            num_chapters=num_chapters,
            word_count_per_chapter=word_count_per_chapter,
            created_at=now,
            updated_at=now,
            llm_config=llm_config,
            embedding_config=embedding_config,
        )
        await self._storage.save_project(project)
        return project

    async def list_projects(self) -> list[NovelProject]:
        self._check_initialized()
        return await self._storage.list_projects()

    async def get_project(self, project_id: str) -> Optional[NovelProject]:
        self._check_initialized()
        return await self._storage.get_project(project_id)

    async def delete_project(self, project_id: str):
        self._check_initialized()
        await self._storage.delete_project(project_id)

    async def close(self):
        if self._storage:
            await self._storage.close()
