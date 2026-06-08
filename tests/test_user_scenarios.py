"""用户场景模拟测试 - 测试所有暴露的接口"""
import asyncio
import os
import tempfile
import gc

import pytest

from src.adapters.llm import LLMAdapterFactory, BaseLLMAdapter
from src.adapters.embedding import EmbeddingAdapterFactory, BaseEmbeddingAdapter
from src.adapters.vectorstore import FAISSVectorStore
from src.core.models import (
    LLMConfig, EmbeddingConfig, NovelProject,
    PipelineStage, ChapterDraft
)
from src.core.pipeline import NovelPipeline
from src.core.state import StateManager
from src.project.manager import ProjectManager
from src.project.export import NovelExporter


# ============ 1. LLM 适配器接口测试 ============

class TestLLMAdapterInterface:
    """测试 LLM 适配器的所有公开接口"""

    def test_create_openai_adapter(self):
        """用户配置 OpenAI API 后能否创建适配器"""
        config = LLMConfig(
            provider="openai",
            api_key="sk-test-key",
            base_url="https://api.openai.com/v1",
            model_name="gpt-4o-mini",
            temperature=0.7,
            max_tokens=4096,
        )
        adapter = LLMAdapterFactory.create(config)
        assert isinstance(adapter, BaseLLMAdapter)
        assert hasattr(adapter, "invoke")
        assert hasattr(adapter, "invoke_stream")

    def test_create_deepseek_adapter(self):
        """用户配置 DeepSeek API 后能否创建适配器"""
        config = LLMConfig(
            provider="deepseek",
            api_key="sk-test-key",
            base_url="https://api.deepseek.com/v1",
            model_name="deepseek-chat",
        )
        adapter = LLMAdapterFactory.create(config)
        assert isinstance(adapter, BaseLLMAdapter)

    def test_create_gemini_adapter(self):
        """用户配置 Gemini API 后能否创建适配器"""
        pytest.importorskip("google.genai")
        config = LLMConfig(
            provider="gemini",
            api_key="test-key",
            base_url="https://generativelanguage.googleapis.com",
            model_name="gemini-pro",
        )
        adapter = LLMAdapterFactory.create(config)
        assert isinstance(adapter, BaseLLMAdapter)

    def test_create_ollama_adapter(self):
        """用户配置 Ollama 后能否创建适配器"""
        config = LLMConfig(
            provider="ollama",
            api_key="ollama",
            base_url="http://localhost:11434/v1",
            model_name="llama2",
        )
        adapter = LLMAdapterFactory.create(config)
        assert isinstance(adapter, BaseLLMAdapter)

    def test_list_available_providers(self):
        """用户能否查看支持的 LLM 提供商"""
        providers = list(LLMAdapterFactory._registry.keys())
        assert "openai" in providers
        assert "deepseek" in providers
        assert "gemini" in providers
        assert "ollama" in providers

    def test_unknown_provider_raises_error(self):
        """配置不存在的提供商时是否报错"""
        config = LLMConfig(
            provider="unknown_provider",
            api_key="test",
            base_url="https://example.com",
            model_name="test",
        )
        with pytest.raises(ValueError, match="Unknown provider"):
            LLMAdapterFactory.create(config)


# ============ 2. Embedding 适配器接口测试 ============

class TestEmbeddingAdapterInterface:
    """测试 Embedding 适配器的所有公开接口"""

    def test_create_openai_embedding(self):
        """用户配置 OpenAI Embedding 后能否创建适配器"""
        config = EmbeddingConfig(
            provider="openai",
            api_key="sk-test-key",
            base_url="https://api.openai.com/v1",
            model_name="text-embedding-ada-002",
        )
        adapter = EmbeddingAdapterFactory.create(config)
        assert isinstance(adapter, BaseEmbeddingAdapter)
        assert hasattr(adapter, "embed_documents")
        assert hasattr(adapter, "embed_query")

    def test_create_ollama_embedding(self):
        """用户配置 Ollama Embedding 后能否创建适配器"""
        config = EmbeddingConfig(
            provider="ollama",
            api_key="",
            base_url="http://localhost:11434",
            model_name="nomic-embed-text",
        )
        adapter = EmbeddingAdapterFactory.create(config)
        assert isinstance(adapter, BaseEmbeddingAdapter)

    def test_list_embedding_providers(self):
        """用户能否查看支持的 Embedding 提供商"""
        providers = list(EmbeddingAdapterFactory._registry.keys())
        assert "openai" in providers
        assert "ollama" in providers


# ============ 3. 项目管理接口测试 ============

def _get_tmp_path():
    """获取不含中文字符的临时路径"""
    return os.path.join(os.environ.get("TEMP", "C:\\Temp"), "novel_test_" + str(os.getpid()))


class TestProjectManagerInterface:
    """测试项目管理器的所有公开接口"""

    @pytest.mark.asyncio
    async def test_create_project(self):
        """用户能否创建新项目"""
        tmpdir = _get_tmp_path()
        os.makedirs(tmpdir, exist_ok=True)
        try:
            manager = ProjectManager(data_dir=tmpdir)
            await manager.init()

            project = await manager.create_project(
                name="我的第一部小说",
                topic="一个普通少年获得神秘力量后的故事",
                genre="奇幻",
                num_chapters=10,
                word_count_per_chapter=3000,
                llm_config=LLMConfig(
                    provider="openai",
                    api_key="sk-test",
                    base_url="https://api.openai.com/v1",
                    model_name="gpt-4o-mini",
                ),
                embedding_config=EmbeddingConfig(
                    provider="openai",
                    api_key="sk-test",
                    base_url="https://api.openai.com/v1",
                    model_name="text-embedding-ada-002",
                ),
            )

            assert project.name == "我的第一部小说"
            assert project.topic == "一个普通少年获得神秘力量后的故事"
            assert project.num_chapters == 10
            assert project.id is not None

            await manager.close()
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_list_projects(self):
        """用户能否查看项目列表"""
        tmpdir = _get_tmp_path()
        os.makedirs(tmpdir, exist_ok=True)
        try:
            manager = ProjectManager(data_dir=tmpdir)
            await manager.init()

            await manager.create_project(
                name="项目1", topic="主题1", genre="奇幻",
                num_chapters=5, word_count_per_chapter=2000,
                llm_config=LLMConfig(provider="openai", api_key="test", base_url="https://api.openai.com/v1", model_name="gpt-4o"),
                embedding_config=EmbeddingConfig(provider="openai", api_key="test", base_url="https://api.openai.com/v1", model_name="text-embedding-ada-002"),
            )
            await manager.create_project(
                name="项目2", topic="主题2", genre="科幻",
                num_chapters=10, word_count_per_chapter=3000,
                llm_config=LLMConfig(provider="openai", api_key="test", base_url="https://api.openai.com/v1", model_name="gpt-4o"),
                embedding_config=EmbeddingConfig(provider="openai", api_key="test", base_url="https://api.openai.com/v1", model_name="text-embedding-ada-002"),
            )

            projects = await manager.list_projects()
            assert len(projects) == 2

            await manager.close()
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_get_project(self):
        """用户能否获取项目详情"""
        tmpdir = _get_tmp_path()
        os.makedirs(tmpdir, exist_ok=True)
        try:
            manager = ProjectManager(data_dir=tmpdir)
            await manager.init()

            created = await manager.create_project(
                name="测试项目", topic="测试主题", genre="奇幻",
                num_chapters=5, word_count_per_chapter=2000,
                llm_config=LLMConfig(provider="openai", api_key="test", base_url="https://api.openai.com/v1", model_name="gpt-4o"),
                embedding_config=EmbeddingConfig(provider="openai", api_key="test", base_url="https://api.openai.com/v1", model_name="text-embedding-ada-002"),
            )

            loaded = await manager.get_project(created.id)
            assert loaded is not None
            assert loaded.name == "测试项目"
            assert loaded.id == created.id

            await manager.close()
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_delete_project(self):
        """用户能否删除项目"""
        tmpdir = _get_tmp_path()
        os.makedirs(tmpdir, exist_ok=True)
        try:
            manager = ProjectManager(data_dir=tmpdir)
            await manager.init()

            project = await manager.create_project(
                name="待删除", topic="主题", genre="奇幻",
                num_chapters=5, word_count_per_chapter=2000,
                llm_config=LLMConfig(provider="openai", api_key="test", base_url="https://api.openai.com/v1", model_name="gpt-4o"),
                embedding_config=EmbeddingConfig(provider="openai", api_key="test", base_url="https://api.openai.com/v1", model_name="text-embedding-ada-002"),
            )

            await manager.delete_project(project.id)
            loaded = await manager.get_project(project.id)
            assert loaded is None

            await manager.close()
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)


# ============ 4. 生成管线接口测试 ============

class TestPipelineInterface:
    """测试生成管线的所有公开接口"""

    @pytest.mark.asyncio
    async def test_pipeline_initial_state(self):
        """管线初始化后状态是否正确"""
        from unittest.mock import AsyncMock
        llm = AsyncMock()
        pipeline = NovelPipeline(llm=llm)

        assert pipeline.stage == PipelineStage.IDLE
        assert pipeline.setting is None
        assert pipeline.directory is None

    @pytest.mark.asyncio
    async def test_pipeline_generate_settings_interface(self):
        """generate_settings 接口是否正确"""
        from unittest.mock import AsyncMock
        llm = AsyncMock()
        llm.invoke = AsyncMock(return_value="Test seed content")

        pipeline = NovelPipeline(llm=llm)

        # 检查方法签名
        import inspect
        sig = inspect.signature(pipeline.generate_settings)
        params = list(sig.parameters.keys())
        assert "topic" in params
        assert "genre" in params
        assert "num_chapters" in params
        assert "word_count" in params

    @pytest.mark.asyncio
    async def test_pipeline_generate_directory_interface(self):
        """generate_directory 接口是否正确"""
        from unittest.mock import AsyncMock
        llm = AsyncMock()
        pipeline = NovelPipeline(llm=llm)

        import inspect
        sig = inspect.signature(pipeline.generate_directory)
        params = list(sig.parameters.keys())
        assert "num_chapters" in params

    @pytest.mark.asyncio
    async def test_pipeline_generate_chapter_draft_interface(self):
        """generate_chapter_draft 接口是否正确"""
        from unittest.mock import AsyncMock
        llm = AsyncMock()
        pipeline = NovelPipeline(llm=llm)

        import inspect
        sig = inspect.signature(pipeline.generate_chapter_draft)
        params = list(sig.parameters.keys())
        assert "chapter_num" in params

    @pytest.mark.asyncio
    async def test_pipeline_finalize_chapter_interface(self):
        """finalize_chapter 接口是否正确"""
        from unittest.mock import AsyncMock
        llm = AsyncMock()
        pipeline = NovelPipeline(llm=llm)

        import inspect
        sig = inspect.signature(pipeline.finalize_chapter)
        params = list(sig.parameters.keys())
        assert "chapter_num" in params
        assert "draft" in params

    @pytest.mark.asyncio
    async def test_pipeline_check_consistency_interface(self):
        """check_consistency 接口是否正确"""
        from unittest.mock import AsyncMock
        llm = AsyncMock()
        pipeline = NovelPipeline(llm=llm)

        import inspect
        sig = inspect.signature(pipeline.check_consistency)
        params = list(sig.parameters.keys())
        assert "chapter_num" in params

    @pytest.mark.asyncio
    async def test_pipeline_progress_callback(self):
        """进度回调是否正常工作"""
        from unittest.mock import AsyncMock

        progress_calls = []

        async def on_progress(msg, progress):
            progress_calls.append((msg, progress))

        llm = AsyncMock()
        llm.invoke = AsyncMock(return_value="Test content")

        pipeline = NovelPipeline(llm=llm, on_progress=on_progress)
        await pipeline.generate_settings(
            topic="测试", genre="奇幻", num_chapters=3, word_count=3000
        )

        assert len(progress_calls) > 0
        assert progress_calls[-1][1] == 1.0  # 最后进度应该是 100%


# ============ 5. 向量存储接口测试 ============

class TestVectorStoreInterface:
    """测试向量存储的所有公开接口"""

    def test_vectorstore_initialization(self):
        """向量存储能否正常初始化"""
        store = FAISSVectorStore(dimension=4, index_path="data/test_vs_init")
        assert store.dimension == 4

    @pytest.mark.asyncio
    async def test_vectorstore_add_and_search(self):
        """向量存储能否添加和搜索"""
        store = FAISSVectorStore(dimension=3, index_path="data/test_vs_search")
        try:
            await store.add_texts(
                texts=["hello world", "foo bar"],
                embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                metadatas=[{"source": "a"}, {"source": "b"}],
            )

            results = await store.search(
                query="hello",
                embedding=[1.0, 0.0, 0.0],
                k=2,
            )

            assert len(results) > 0
            assert results[0].text == "hello world"
        finally:
            store.clear()

    def test_vectorstore_clear(self):
        """向量存储能否清空"""
        store = FAISSVectorStore(dimension=3, index_path="data/test_vs_clear")
        store.clear()
        assert len(store._texts) == 0


# ============ 6. 导出接口测试 ============

class TestExportInterface:
    """测试导出功能的所有公开接口"""

    def test_export_txt(self):
        """能否导出为 TXT 格式"""
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = NovelExporter()
            chapters = {
                1: ("开端", "这是第一章的内容。"),
                2: ("发展", "这是第二章的内容。"),
            }
            output_path = os.path.join(tmpdir, "novel.txt")
            exporter.export_txt(chapters, "测试小说", output_path)

            assert os.path.exists(output_path)
            with open(output_path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "开端" in content
            assert "发展" in content

    def test_export_epub(self):
        """能否导出为 EPUB 格式"""
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = NovelExporter()
            chapters = {1: ("开端", "第一章内容")}
            output_path = os.path.join(tmpdir, "novel.epub")
            exporter.export_epub(chapters, "测试小说", "作者", output_path)
            assert os.path.exists(output_path)

    def test_export_pdf(self):
        """能否导出为 PDF 格式"""
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = NovelExporter()
            chapters = {1: ("开端", "Chapter 1 content")}
            output_path = os.path.join(tmpdir, "novel.pdf")
            exporter.export_pdf(chapters, "测试小说", output_path)
            assert os.path.exists(output_path)


# ============ 7. 状态管理接口测试 ============

class TestStateManagerInterface:
    """测试状态管理器的所有公开接口"""

    def test_state_manager_initialization(self):
        """状态管理器能否正常初始化"""
        manager = StateManager()
        assert manager.state.global_summary == ""
        assert len(manager.state.characters) == 0

    @pytest.mark.asyncio
    async def test_get_context_for_chapter(self):
        """能否获取章节上下文"""
        from src.core.models import ChapterEntry

        manager = StateManager()
        entry = ChapterEntry(
            number=1, title="第一章", role="引入",
            purpose="建立世界观", suspense_level=3,
            foreshadowing="伏笔", twist_level=2, summary="摘要"
        )

        context = await manager.get_context_for_chapter(
            chapter_num=1,
            chapter_entry=entry,
            user_guidance="测试指导"
        )

        assert context is not None
        assert context.chapter_entry == entry
        assert context.user_guidance == "测试指导"


# ============ 8. GUI 接口测试 ============

class TestGUIInterface:
    """测试 GUI 的公开接口"""

    def test_gui_import(self):
        """GUI 模块能否正常导入"""
        from src.ui.app import NovelGeneratorApp
        assert NovelGeneratorApp is not None

    def test_styles_import(self):
        """样式模块能否正常导入"""
        from src.ui.styles import COLORS, FONTS
        assert "primary" in COLORS
        assert "title" in FONTS


# ============ 9. 完整用户流程测试 ============

class TestCompleteUserFlow:
    """模拟完整用户使用流程"""

    @pytest.mark.asyncio
    async def test_full_user_workflow(self):
        """完整流程：创建项目 -> 生成设定 -> 生成目录 -> 生成章节 -> 定稿 -> 导出"""
        from unittest.mock import AsyncMock

        # 模拟 LLM 返回（中文格式）
        responses = {
            "seed": "当一个少年获得神秘力量，他必须学会掌控这份力量来保护所爱之人...",
            "characters": "**李明**\n姓名: 李明\n年龄: 17\n背景: 普通高中生\n弧线: 从普通人到英雄",
            "world": "物理维度: 现代都市\n社会维度: 普通社会\n隐喻维度: 命运之线",
            "plot": "第一幕: 少年获得力量\n第二幕: 面对挑战\n第三幕: 成长",
            "directory": "第1章 - 开端\n标题: 开端\n本章定位: 引入\n核心作用: 建立世界观\n悬念密度: 3\n伏笔操作: 神秘力量\n认知颠覆: 2\n本章简述: 少年发现自己有超能力",
            "chapter": "在一个普通的早晨，李明发现自己能看到别人看不到的东西...",
            "summary": "第一章：李明发现自己有超能力",
            "character_state": "[李明]\n身体状态: 正常\n心理状态: 震惊",
            "consistency": "未发现一致性问题",
        }

        call_log = []

        async def mock_invoke(prompt):
            call_log.append(prompt[:50])
            # 根据中文关键词匹配
            if "章节目录" in prompt or "节奏分布" in prompt:
                return responses["directory"]
            elif "角色塑造专家" in prompt or "角色弧光理论" in prompt:
                return responses["characters"]
            elif "世界构建专家" in prompt or "三维交织" in prompt:
                return responses["world"]
            elif "情节架构师" in prompt or "三幕式结构" in prompt:
                return responses["plot"]
            elif "雪花写作法" in prompt:
                return responses["seed"]
            elif "摘要" in prompt:
                return responses["summary"]
            elif "角色状态" in prompt:
                return responses["character_state"]
            elif "一致性" in prompt:
                return responses["consistency"]
            else:
                return responses["chapter"]

        llm = AsyncMock()
        llm.invoke = mock_invoke

        # 创建管线
        pipeline = NovelPipeline(llm=llm)

        # Step 1: 生成设定
        setting = await pipeline.generate_settings(
            topic="少年获得超能力",
            genre="奇幻",
            num_chapters=3,
            word_count=3000,
        )
        assert setting is not None
        assert pipeline.stage == PipelineStage.SETTINGS_DONE

        # Step 2: 生成目录
        directory = await pipeline.generate_directory(num_chapters=3)
        assert directory is not None
        assert len(directory.entries) > 0
        assert pipeline.stage == PipelineStage.DIRECTORY_DONE

        # Step 3: 生成第一章
        draft1 = await pipeline.generate_chapter_draft(chapter_num=1)
        assert draft1 is not None
        assert draft1.number == 1
        assert len(draft1.content) > 0

        # Step 4: 定稿第一章
        await pipeline.finalize_chapter(chapter_num=1, draft=draft1)
        assert pipeline.stage == PipelineStage.CHAPTER_DONE
        assert pipeline.state_manager.state.global_summary != ""

        # 一致性检查
        report = await pipeline.check_consistency(chapter_num=1)
        assert report.passed

        # 导出
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = NovelExporter()
            chapters = {1: (draft1.title, draft1.content)}
            txt_path = os.path.join(tmpdir, "novel.txt")
            exporter.export_txt(chapters, "测试小说", txt_path)
            assert os.path.exists(txt_path)

        # 验证 LLM 被正确调用
        assert len(call_log) >= 5  # 至少调用了 5 次 LLM


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
