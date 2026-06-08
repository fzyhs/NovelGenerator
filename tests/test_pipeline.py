from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.models import (
    ChapterDirectory,
    ChapterDraft,
    ChapterEntry,
    CharacterProfile,
    ConsistencyReport,
    NovelSetting,
    NovelState,
    PipelineStage,
)
from src.core.pipeline import NovelPipeline
from src.core.state import StateManager


def _make_mock_llm() -> AsyncMock:
    llm = AsyncMock()
    llm.invoke = AsyncMock(return_value="test response")
    return llm


def test_pipeline_init():
    llm = _make_mock_llm()
    pipeline = NovelPipeline(llm=llm)

    assert pipeline.llm is llm
    assert pipeline.embedding is None
    assert pipeline.vectorstore is None
    assert isinstance(pipeline.state_manager, StateManager)
    assert pipeline.on_progress is None
    assert pipeline.stage == PipelineStage.IDLE
    assert pipeline.setting is None
    assert pipeline.directory is None


def test_pipeline_init_with_all_params():
    llm = _make_mock_llm()
    embedding = MagicMock()
    vectorstore = MagicMock()
    state_manager = StateManager()
    on_progress = AsyncMock()

    pipeline = NovelPipeline(
        llm=llm,
        embedding=embedding,
        vectorstore=vectorstore,
        state_manager=state_manager,
        on_progress=on_progress,
    )

    assert pipeline.llm is llm
    assert pipeline.embedding is embedding
    assert pipeline.vectorstore is vectorstore
    assert pipeline.state_manager is state_manager
    assert pipeline.on_progress is on_progress


@pytest.mark.asyncio
async def test_pipeline_generate_settings():
    llm = _make_mock_llm()

    character_response = """\
**Alice**
Name: Alice
Gender: Female
Age: 25
Occupation: Explorer
Background: A brave adventurer
Appearance: Tall with brown eyes
Secret: She is afraid of water
Surface desire: To find treasure
Deep desire: To prove herself
Soul need: To accept herself
Arc: From fear to courage

**Bob**
Name: Bob
Gender: Male
Age: 30
Occupation: Blacksmith
Background: A skilled craftsman
Appearance: Muscular build
Secret: He lost his family
Surface desire: To forge the perfect sword
Deep desire: To protect others
Soul need: To find belonging
Arc: From isolation to community"""

    world_response = """\
Physical: A vast mountainous region with ancient forests
Social: A feudal society with competing kingdoms
Metaphor: The mountains represent the inner struggles of the characters"""

    plot_response = """\
Act One: Alice discovers a mysterious map and sets out on her journey
Act Two: Alice and Bob face increasing dangers as they approach the treasure
Act Three: Alice conquers her fear and finds the treasure, which is self-acceptance"""

    llm.invoke = AsyncMock(
        side_effect=[
            "A one-sentence seed about adventure.",
            character_response,
            world_response,
            plot_response,
        ]
    )

    pipeline = NovelPipeline(llm=llm)
    setting = await pipeline.generate_settings(
        topic="adventure",
        genre="fantasy",
        num_chapters=10,
        word_count=3000,
        user_guidance="Make it exciting",
    )

    assert isinstance(setting, NovelSetting)
    assert setting.core_seed == "A one-sentence seed about adventure."
    assert len(setting.characters) == 2
    assert setting.characters[0].name == "Alice"
    assert setting.characters[1].name == "Bob"
    assert setting.world_building is not None
    assert setting.world_building.physical_dimension.startswith("A vast mountainous")
    assert setting.plot_architecture is not None
    assert "Alice discovers" in setting.plot_architecture.act_one
    assert pipeline.stage == PipelineStage.SETTINGS_DONE
    assert pipeline.setting is setting
    assert llm.invoke.call_count == 4


@pytest.mark.asyncio
async def test_pipeline_generate_settings_reports_progress():
    llm = _make_mock_llm()
    llm.invoke = AsyncMock(return_value="response")

    progress_messages: list[tuple[str, float]] = []

    async def on_progress(message: str, progress: float) -> None:
        progress_messages.append((message, progress))

    pipeline = NovelPipeline(llm=llm, on_progress=on_progress)
    await pipeline.generate_settings(
        topic="test",
        genre="sci-fi",
        num_chapters=5,
        word_count=2000,
    )

    assert len(progress_messages) == 5
    assert progress_messages[0][1] == 0.0
    assert progress_messages[-1][1] == 1.0


@pytest.mark.asyncio
async def test_pipeline_generate_directory():
    llm = _make_mock_llm()
    directory_response = """\
Chapter 1: The Beginning
Title: The Beginning
Role: opening
Purpose: Introduce the protagonist
Suspense level: 3
Foreshadowing: A mysterious letter
Plot twist level: 1
Summary: Alice receives a call to adventure.

Chapter 2: The Journey
Title: The Journey
Role: rising
Purpose: Build tension
Suspense level: 5
Foreshadowing: Dark clouds gathering
Plot twist level: 2
Summary: Alice sets out on her journey."""

    llm.invoke = AsyncMock(return_value=directory_response)

    pipeline = NovelPipeline(llm=llm)
    pipeline.setting = NovelSetting(core_seed="seed")

    directory = await pipeline.generate_directory(num_chapters=2, user_guidance="Keep it short")

    assert isinstance(directory, ChapterDirectory)
    assert len(directory.entries) == 2
    assert directory.entries[0].number == 1
    assert directory.entries[0].title == "The Beginning"
    assert directory.entries[1].number == 2
    assert pipeline.stage == PipelineStage.DIRECTORY_DONE
    assert pipeline.directory is directory


@pytest.mark.asyncio
async def test_pipeline_generate_chapter_draft():
    llm = _make_mock_llm()
    llm.invoke = AsyncMock(return_value="This is the chapter content. " * 50)

    entry = ChapterEntry(
        number=1,
        title="The Beginning",
        role="opening",
        purpose="Introduce the protagonist",
        suspense_level=3,
        foreshadowing="A mysterious letter",
        twist_level=1,
        summary="Alice receives a call to adventure.",
    )
    directory = ChapterDirectory(entries=[entry])

    state = NovelState()
    state_manager = StateManager(state=state, llm=llm)

    pipeline = NovelPipeline(llm=llm, state_manager=state_manager)
    pipeline.setting = NovelSetting(core_seed="A test seed")
    pipeline.directory = directory

    draft = await pipeline.generate_chapter_draft(chapter_num=1, user_guidance="Be creative")

    assert isinstance(draft, ChapterDraft)
    assert draft.number == 1
    assert draft.title == "The Beginning"
    assert len(draft.content) > 0
    assert draft.word_count > 0
    assert pipeline.stage == PipelineStage.CHAPTER_DRAFT


@pytest.mark.asyncio
async def test_pipeline_finalize_chapter():
    llm = _make_mock_llm()
    llm.invoke = AsyncMock(return_value="updated state")

    entry = ChapterEntry(
        number=1,
        title="The Beginning",
        role="opening",
        purpose="Introduce the protagonist",
        suspense_level=3,
        foreshadowing="A mysterious letter",
        twist_level=1,
        summary="Alice receives a call to adventure.",
    )
    directory = ChapterDirectory(entries=[entry])

    state_manager = StateManager(llm=llm)

    pipeline = NovelPipeline(llm=llm, state_manager=state_manager)
    pipeline.directory = directory

    draft = ChapterDraft(
        number=1,
        title="The Beginning",
        content="Alice opened the door.",
        word_count=4,
    )

    await pipeline.finalize_chapter(chapter_num=1, draft=draft)

    assert pipeline.stage == PipelineStage.CHAPTER_DONE


@pytest.mark.asyncio
async def test_pipeline_check_consistency():
    llm = _make_mock_llm()
    llm.invoke = AsyncMock(
        return_value='[{"severity": "warning", "category": "character", "description": "Alice eye color changed", "location": "paragraph 3"}]'
    )

    entry = ChapterEntry(
        number=1,
        title="The Beginning",
        role="opening",
        purpose="Introduce the protagonist",
        suspense_level=3,
        foreshadowing="A mysterious letter",
        twist_level=1,
        summary="Alice receives a call to adventure.",
    )
    directory = ChapterDirectory(entries=[entry])

    state = NovelState()
    state.chapter_summaries[1] = "Alice opened the door and found a map."
    state_manager = StateManager(state=state, llm=llm)

    pipeline = NovelPipeline(llm=llm, state_manager=state_manager)
    pipeline.directory = directory

    report = await pipeline.check_consistency(chapter_num=1)

    assert isinstance(report, ConsistencyReport)
    assert len(report.issues) == 1
    assert report.issues[0].severity == "warning"
    assert report.issues[0].category == "character"
    assert report.passed is False


@pytest.mark.asyncio
async def test_pipeline_check_consistency_no_issues():
    llm = _make_mock_llm()
    llm.invoke = AsyncMock(return_value="[]")

    entry = ChapterEntry(
        number=1,
        title="The Beginning",
        role="opening",
        purpose="Introduce the protagonist",
        suspense_level=3,
        foreshadowing="A mysterious letter",
        twist_level=1,
        summary="Alice receives a call to adventure.",
    )
    directory = ChapterDirectory(entries=[entry])

    state = NovelState()
    state.chapter_summaries[1] = "Alice opened the door."
    state_manager = StateManager(state=state, llm=llm)

    pipeline = NovelPipeline(llm=llm, state_manager=state_manager)
    pipeline.directory = directory

    report = await pipeline.check_consistency(chapter_num=1)

    assert isinstance(report, ConsistencyReport)
    assert len(report.issues) == 0
    assert report.passed is True


def test_get_chapter_entry_raises_when_no_directory():
    llm = _make_mock_llm()
    pipeline = NovelPipeline(llm=llm)

    with pytest.raises(ValueError, match="章节目录尚未生成"):
        pipeline._get_chapter_entry(1)


def test_get_chapter_entry_raises_when_chapter_not_found():
    llm = _make_mock_llm()
    pipeline = NovelPipeline(llm=llm)
    pipeline.directory = ChapterDirectory(
        entries=[
            ChapterEntry(
                number=1,
                title="Ch1",
                role="opening",
                purpose="intro",
                suspense_level=3,
                foreshadowing="none",
                twist_level=1,
                summary="test",
            )
        ]
    )

    with pytest.raises(ValueError, match="第5章不在目录中"):
        pipeline._get_chapter_entry(5)


def test_format_setting_with_no_setting():
    llm = _make_mock_llm()
    pipeline = NovelPipeline(llm=llm)
    assert pipeline._format_setting() == ""


def test_format_setting_with_full_setting():
    llm = _make_mock_llm()
    pipeline = NovelPipeline(llm=llm)
    pipeline.setting = NovelSetting(
        core_seed="A test seed",
        characters=[
            CharacterProfile(
                name="Alice",
                background="Explorer",
                appearance="Tall",
                gender="Female",
                age=25,
                occupation="Adventurer",
                secret="Afraid of water",
                surface_desire="Treasure",
                deep_desire="Purpose",
                soul_need="Acceptance",
                arc="Fear to courage",
            )
        ],
    )

    result = pipeline._format_setting()
    assert "A test seed" in result
    assert "Alice" in result
    assert "Explorer" in result


class TestParseCharacters:
    def _make_pipeline(self):
        return NovelPipeline(llm=_make_mock_llm())

    def test_parse_characters_chinese_format(self):
        pipeline = self._make_pipeline()
        text = """\
**林风**
姓名: 林风
性别: 男
年龄: 18
职业: 学生
背景: 一个普通的高中生，偶然获得神秘力量
外貌: 中等身材，黑发短发
秘密: 他能看到别人看不到的东西
表面追求: 想要过普通的生活
深层渴望: 找到自己的归属
灵魂需求: 理解力量的真正含义
弧线: 从逃避到接受

**苏雨**
姓名: 苏雨
性别: 女
年龄: 17
职业: 学生
背景: 校园里的天才少女，隐藏着不为人知的身份
外貌: 长发飘逸，气质清冷
秘密: 她是古老组织的后裔
表面追求: 追求知识和真理
深层渴望: 保护重要的人
灵魂需求: 找到值得守护的信念
弧线: 从冷漠到热忱"""
        characters = pipeline._parse_characters(text)
        assert len(characters) == 2
        assert characters[0].name == "林风"
        assert characters[0].gender == "男"
        assert characters[0].age == 18
        assert characters[0].background == "一个普通的高中生，偶然获得神秘力量"
        assert characters[1].name == "苏雨"
        assert characters[1].gender == "女"

    def test_parse_characters_english_format(self):
        pipeline = self._make_pipeline()
        text = """\
**Alice**
Name: Alice
Gender: Female
Age: 25
Occupation: Explorer
Background: A brave adventurer
Appearance: Tall with brown eyes
Secret: She is afraid of water
Surface desire: To find treasure
Deep desire: To prove herself
Soul need: To accept herself
Arc: From fear to courage"""
        characters = pipeline._parse_characters(text)
        assert len(characters) == 1
        assert characters[0].name == "Alice"
        assert characters[0].gender == "Female"
        assert characters[0].age == 25

    def test_parse_characters_chinese_label_format(self):
        pipeline = self._make_pipeline()
        text = """\
**林风**
姓名: 林风
背景: 一个普通的少年，偶然获得神秘力量
性别: 男
年龄: 18
秘密: 能看到异象

**苏雨**
姓名: 苏雨
背景: 天才少女，古老组织的后裔
性别: 女
年龄: 17
秘密: 身世之谜"""
        characters = pipeline._parse_characters(text)
        assert len(characters) == 2
        assert characters[0].name == "林风"
        assert characters[1].name == "苏雨"


class TestParseWorldBuilding:
    def _make_pipeline(self):
        return NovelPipeline(llm=_make_mock_llm())

    def test_parse_world_building_chinese_format(self):
        pipeline = self._make_pipeline()
        text = """\
物理维度: 一个由五大元素构成的奇幻世界，每个元素都有对应的守护者。大陆中央矗立着古老的元素塔，是力量的源泉。

社会维度: 五大王国各据一方，彼此之间既有合作也有冲突。元素守护者是各王国的最高权力象征。

隐喻维度: 五大元素代表人性的五个方面——勇气、智慧、慈悲、坚韧和希望。主角的旅程是寻找内心平衡的过程。"""
        wb = pipeline._parse_world_building(text)
        assert "五大元素" in wb.physical_dimension
        assert "五大王国" in wb.social_dimension
        assert "人性的五个方面" in wb.metaphor_dimension

    def test_parse_world_building_english_format(self):
        pipeline = self._make_pipeline()
        text = """\
Physical: A vast mountainous region with ancient forests and hidden valleys.

Social: A feudal society with competing kingdoms and a complex caste system.

Metaphor: The mountains represent the inner struggles of the characters."""
        wb = pipeline._parse_world_building(text)
        assert "mountainous" in wb.physical_dimension
        assert "feudal" in wb.social_dimension
        assert "mountains represent" in wb.metaphor_dimension

    def test_parse_world_building_multiline_chinese(self):
        pipeline = self._make_pipeline()
        text = """\
物理维度:
世界由五大元素构成。
每个元素都有对应的守护者。
大陆中央矗立着古老的元素塔。

社会维度:
五大王国各据一方。
元素守护者是各王国的最高权力象征。

隐喻维度:
五大元素代表人性的五个方面。
主角的旅程是寻找内心平衡的过程。"""
        wb = pipeline._parse_world_building(text)
        assert "五大元素构成" in wb.physical_dimension
        assert "五大王国" in wb.social_dimension
        assert "人性的五个方面" in wb.metaphor_dimension


class TestParsePlotArchitecture:
    def _make_pipeline(self):
        return NovelPipeline(llm=_make_mock_llm())

    def test_parse_plot_architecture_chinese_format(self):
        pipeline = self._make_pipeline()
        text = """\
第一幕: 主角林风在一次意外中获得了神秘力量，发现自己能看到普通人看不到的东西。在困惑和恐惧中，他遇到了苏雨，得知了一个隐藏千年的秘密。

第二幕: 林风在苏雨的帮助下开始修炼，但黑暗势力也在暗中窥视。随着力量的增长，林风发现自己的身世与这个世界的命运紧密相连。

第三幕: 最终的决战在元素塔展开。林风必须做出选择——是毁灭还是拯救。他最终选择了牺牲自己来封印黑暗，但意外地获得了新生。"""
        pa = pipeline._parse_plot_architecture(text)
        assert "意外中获得了神秘力量" in pa.act_one
        assert "黑暗势力" in pa.act_two
        assert "最终的决战" in pa.act_three

    def test_parse_plot_architecture_english_format(self):
        pipeline = self._make_pipeline()
        text = """\
Act One: Alice discovers a mysterious map and sets out on her journey with Bob.

Act Two: Alice and Bob face increasing dangers as they approach the treasure location.

Act Three: Alice conquers her fear and finds the treasure, which is really self-acceptance."""
        pa = pipeline._parse_plot_architecture(text)
        assert "mysterious map" in pa.act_one
        assert "increasing dangers" in pa.act_two
        assert "self-acceptance" in pa.act_three

    def test_parse_plot_architecture_multiline_chinese(self):
        pipeline = self._make_pipeline()
        text = """\
第一幕:
林风是一个普通的高中生。
在一次意外中获得了神秘力量。
发现自己能看到普通人看不到的东西。

第二幕:
林风开始修炼自己的力量。
但黑暗势力也在暗中窥视。
随着力量的增长，危机也在逼近。

第三幕:
最终的决战在元素塔展开。
林风必须做出选择。
他最终选择了牺牲自己来封印黑暗。"""
        pa = pipeline._parse_plot_architecture(text)
        assert "普通的高中生" in pa.act_one
        assert "修炼自己的力量" in pa.act_two
        assert "最终的决战" in pa.act_three
