import tempfile
from pathlib import Path

from src.core.models import EmbeddingConfig, LLMConfig
from src.project.manager import ProjectManager


def _make_llm_config() -> LLMConfig:
    return LLMConfig(
        provider="openai",
        api_key="sk-test",
        base_url="https://api.openai.com/v1",
        model_name="gpt-4",
    )


def _make_embedding_config() -> EmbeddingConfig:
    return EmbeddingConfig(
        provider="openai",
        api_key="sk-test",
        base_url="https://api.openai.com/v1",
        model_name="text-embedding-3-small",
    )


async def test_project_crud():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ProjectManager(data_dir=tmpdir)
        await manager.init()

        assert Path(tmpdir, "projects.db").exists()

        projects = await manager.list_projects()
        assert projects == []

        project = await manager.create_project(
            name="My Novel",
            topic="A hero's journey",
            genre="fantasy",
            num_chapters=20,
            word_count_per_chapter=3000,
            llm_config=_make_llm_config(),
            embedding_config=_make_embedding_config(),
        )

        assert project.name == "My Novel"
        assert project.topic == "A hero's journey"
        assert project.genre == "fantasy"
        assert project.num_chapters == 20
        assert project.word_count_per_chapter == 3000
        assert project.llm_config.provider == "openai"
        assert project.embedding_config.model_name == "text-embedding-3-small"

        projects = await manager.list_projects()
        assert len(projects) == 1
        assert projects[0].id == project.id

        fetched = await manager.get_project(project.id)
        assert fetched is not None
        assert fetched.name == "My Novel"
        assert fetched.llm_config == project.llm_config
        assert fetched.embedding_config == project.embedding_config

        missing = await manager.get_project("nonexistent-id")
        assert missing is None

        await manager.delete_project(project.id)

        projects = await manager.list_projects()
        assert len(projects) == 0

        deleted = await manager.get_project(project.id)
        assert deleted is None

        await manager.close()
