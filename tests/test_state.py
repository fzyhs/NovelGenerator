import pytest

from src.core.models import (
    ChapterContext,
    ChapterEntry,
    CharacterState,
    NovelState,
)
from src.core.state import StateManager


def test_state_manager_init():
    sm = StateManager()
    assert isinstance(sm.state, NovelState)
    assert sm.state.global_summary == ""
    assert sm.state.characters == {}
    assert sm.llm is None
    assert sm.embedding is None
    assert sm.vectorstore is None

    custom_state = NovelState(global_summary="existing summary")
    sm2 = StateManager(state=custom_state)
    assert sm2.state.global_summary == "existing summary"


@pytest.mark.asyncio
async def test_get_context():
    state = NovelState(global_summary="A story about adventure")
    state.characters["Alice"] = CharacterState(
        name="Alice",
        raw_text="Alice：\n├──状态\n│  ├──身体状态：健康\n│  └──心理状态：好奇",
    )
    state.chapter_summaries[1] = "Alice began her journey."

    entry = ChapterEntry(
        number=2,
        title="The Forest",
        role="rising",
        purpose="Introduce the forest",
        suspense_level=5,
        foreshadowing="Dark shadows",
        twist_level=2,
        summary="Alice enters the dark forest.",
    )

    sm = StateManager(state=state)
    ctx = await sm.get_context_for_chapter(
        chapter_num=2,
        chapter_entry=entry,
        user_guidance="Keep it suspenseful",
    )

    assert isinstance(ctx, ChapterContext)
    assert ctx.global_summary == "A story about adventure"
    assert "Alice" in ctx.character_states
    # 新格式：character_states 是 {name: raw_text}
    assert isinstance(ctx.character_states["Alice"], str)
    assert "身体状态" in ctx.character_states["Alice"]
    assert ctx.previous_chapter_text == "Alice began her journey."
    assert ctx.chapter_entry is entry
    assert ctx.user_guidance == "Keep it suspenseful"


class TestKeywordSearch:
    """测试无 Embedding 时的关键词检索 fallback"""

    def test_keyword_search_basic(self):
        """关键词匹配：查询与摘要有重叠关键词时应返回"""
        summaries = {
            1: "Alice 在森林中遇到了一条龙",
            2: "Bob 在城堡中学习魔法",
            3: "Alice 和 Bob 一起打败了敌人",
        }
        results = StateManager._keyword_search(
            query="Alice 的森林冒险",
            chapter_summaries=summaries,
            exclude_chapter=3,
            k=2,
        )
        # 第1章包含 "Alice" 和 "森林"，应该排最前
        assert len(results) >= 1
        assert any("Alice" in r and "森林" in r for r in results)

    def test_keyword_search_exclude_current(self):
        """排除当前章节"""
        summaries = {
            1: "Alice 出发冒险",
            2: "Alice 进入森林",
        }
        results = StateManager._keyword_search(
            query="Alice 冒险",
            chapter_summaries=summaries,
            exclude_chapter=2,
            k=2,
        )
        assert len(results) == 1
        assert "出发冒险" in results[0]

    def test_keyword_search_no_match_returns_recent(self):
        """无关键词匹配时返回最近的章节"""
        summaries = {
            1: "天气晴朗",
            2: "天下雨了",
            3: "太阳出来了",
        }
        results = StateManager._keyword_search(
            query="xyznomatch",
            chapter_summaries=summaries,
            exclude_chapter=3,
            k=2,
        )
        # 没有 match，返回最近的 2 章
        assert len(results) == 2

    def test_keyword_search_empty_summaries(self):
        """空摘要字典"""
        results = StateManager._keyword_search(
            query="Alice",
            chapter_summaries={},
            exclude_chapter=0,
            k=3,
        )
        assert results == []

    @pytest.mark.asyncio
    async def test_get_context_uses_keyword_fallback(self):
        """无 embedding 时 get_context_for_chapter 使用关键词 fallback"""
        state = NovelState(global_summary="故事概要")
        state.chapter_summaries[1] = "Alice 在森林中遇到精灵"
        state.chapter_summaries[2] = "Bob 在城堡中练习剑术"

        entry = ChapterEntry(
            number=3,
            title="重逢",
            role="rising",
            purpose="Alice 和 Bob 重逢",
            suspense_level=3,
            foreshadowing="",
            twist_level=1,
            summary="Alice 和 Bob 在森林中重逢",
        )

        sm = StateManager(state=state)
        # 没有 embedding 也没有 vectorstore
        assert sm.embedding is None
        assert sm.vectorstore is None

        ctx = await sm.get_context_for_chapter(
            chapter_num=3,
            chapter_entry=entry,
        )

        # 应该通过关键词 fallback 找到第1章（包含 "Alice" 和 "森林"）
        assert len(ctx.relevant_history) >= 1
        assert any("Alice" in h or "森林" in h for h in ctx.relevant_history)
