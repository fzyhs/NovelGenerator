from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class PipelineStage(Enum):
    IDLE = "idle"
    GENERATING_SETTINGS = "generating_settings"
    SETTINGS_DONE = "settings_done"
    GENERATING_DIRECTORY = "generating_directory"
    DIRECTORY_DONE = "directory_done"
    GENERATING_CHAPTER = "generating_chapter"
    CHAPTER_DRAFT = "chapter_draft"
    FINALIZING = "finalizing"
    CHAPTER_DONE = "chapter_done"


@dataclass
class LLMConfig:
    provider: str
    api_key: str
    base_url: str
    model_name: str
    temperature: float = 0.7
    max_tokens: int = 16384
    timeout: int = 600


@dataclass
class EmbeddingConfig:
    provider: str = ""
    api_key: str = ""
    base_url: str = ""
    model_name: str = ""


@dataclass
class CharacterProfile:
    name: str
    background: str
    appearance: str
    gender: str
    age: int
    occupation: str
    secret: str
    surface_desire: str
    deep_desire: str
    soul_need: str
    arc: str
    relationships: dict[str, str] = field(default_factory=dict)


@dataclass
class WorldBuilding:
    physical_dimension: str
    social_dimension: str
    metaphor_dimension: str


@dataclass
class PlotArchitecture:
    act_one: str
    act_two: str
    act_three: str


@dataclass
class NovelSetting:
    core_seed: str
    characters: list[CharacterProfile] = field(default_factory=list)
    world_building: WorldBuilding | None = None
    plot_architecture: PlotArchitecture | None = None


@dataclass
class ChapterEntry:
    number: int
    title: str
    role: str
    purpose: str
    suspense_level: int
    foreshadowing: str
    twist_level: int
    summary: str


@dataclass
class ChapterDirectory:
    entries: list[ChapterEntry] = field(default_factory=list)


@dataclass
class ChapterDraft:
    number: int
    title: str
    content: str
    word_count: int


@dataclass
class CharacterState:
    """角色状态 - 使用纯文本树形格式存储（参考原始项目）"""
    name: str
    raw_text: str = ""  # 完整的树形文本状态


@dataclass
class PlotArc:
    name: str
    description: str
    status: str = "active"


@dataclass
class NovelState:
    global_summary: str = ""
    characters: dict[str, CharacterState] = field(default_factory=dict)
    plot_arcs: list[PlotArc] = field(default_factory=list)
    chapter_summaries: dict[int, str] = field(default_factory=dict)


@dataclass
class ChapterContext:
    global_summary: str
    character_states: dict[str, Any] = field(default_factory=dict)
    relevant_history: list[str] = field(default_factory=list)
    previous_chapter_text: str = ""
    plot_arcs: list[PlotArc] = field(default_factory=list)
    chapter_entry: ChapterEntry | None = None
    user_guidance: str = ""


@dataclass
class ConsistencyIssue:
    severity: str
    category: str
    description: str
    chapter: int
    location: str = ""


@dataclass
class ConsistencyReport:
    issues: list[ConsistencyIssue] = field(default_factory=list)
    passed: bool = True


@dataclass
class NovelProject:
    id: str
    name: str
    topic: str
    genre: str
    num_chapters: int
    word_count_per_chapter: int
    created_at: datetime
    updated_at: datetime
    llm_config: LLMConfig
    embedding_config: EmbeddingConfig
