from datetime import datetime

from src.core.models import (
    CharacterState,
    ChapterEntry,
    LLMConfig,
    NovelState,
    PlotArc,
)


def test_llm_config_creation():
    config = LLMConfig(
        provider="openai",
        api_key="sk-test",
        base_url="https://api.openai.com/v1",
        model_name="gpt-4",
    )
    assert config.provider == "openai"
    assert config.api_key == "sk-test"
    assert config.base_url == "https://api.openai.com/v1"
    assert config.model_name == "gpt-4"
    assert config.temperature == 0.7
    assert config.max_tokens == 16384
    assert config.timeout == 600

    custom = LLMConfig(
        provider="anthropic",
        api_key="sk-ant",
        base_url="https://api.anthropic.com",
        model_name="claude-3",
        temperature=0.5,
        max_tokens=8192,
        timeout=300,
    )
    assert custom.temperature == 0.5
    assert custom.max_tokens == 8192
    assert custom.timeout == 300


def test_character_state_update():
    state = CharacterState(name="Alice")
    assert state.name == "Alice"
    assert state.raw_text == ""

    state.raw_text = "Alice：\n├──状态\n│  ├──身体状态：健康\n│  └──心理状态：好奇"

    assert "身体状态：健康" in state.raw_text
    assert "心理状态：好奇" in state.raw_text


def test_novel_state_summary():
    state = NovelState()
    assert state.global_summary == ""
    assert state.characters == {}
    assert state.plot_arcs == []
    assert state.chapter_summaries == {}

    state.global_summary = "A fantasy adventure"
    state.characters["Alice"] = CharacterState(name="Alice")
    state.plot_arcs.append(PlotArc(name="Main Quest", description="Defeat the dark lord"))
    state.chapter_summaries[1] = "The hero sets out"

    assert state.global_summary == "A fantasy adventure"
    assert "Alice" in state.characters
    assert len(state.plot_arcs) == 1
    assert state.plot_arcs[0].status == "active"
    assert state.chapter_summaries[1] == "The hero sets out"


def test_chapter_entry_creation():
    entry = ChapterEntry(
        number=1,
        title="The Beginning",
        role="opening",
        purpose="Introduce the protagonist",
        suspense_level=3,
        foreshadowing="Mysterious letter arrives",
        twist_level=1,
        summary="Alice receives a call to adventure",
    )
    assert entry.number == 1
    assert entry.title == "The Beginning"
    assert entry.role == "opening"
    assert entry.purpose == "Introduce the protagonist"
    assert entry.suspense_level == 3
    assert entry.foreshadowing == "Mysterious letter arrives"
    assert entry.twist_level == 1
    assert entry.summary == "Alice receives a call to adventure"
