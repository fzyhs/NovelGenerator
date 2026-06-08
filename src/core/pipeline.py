# -*- coding: utf-8 -*-
"""
小说生成管线
============
实现四步生成流程：设定 → 目录 → 章节草稿 → 定稿
"""

import asyncio
import json
import logging
import re
from typing import Any, Callable, Awaitable

from src.adapters.embedding import BaseEmbeddingAdapter
from src.adapters.llm import BaseLLMAdapter
from src.adapters.vectorstore import FAISSVectorStore
from src.core.models import (
    ChapterDirectory,
    ChapterDraft,
    ChapterEntry,
    CharacterProfile,
    ConsistencyIssue,
    ConsistencyReport,
    NovelSetting,
    PipelineStage,
    PlotArchitecture,
    WorldBuilding,
)
from src.core.prompts import (
    CHAPTER_BLUEPRINT_PROMPT,
    CHARACTER_DYNAMICS_PROMPT,
    CONSISTENCY_CHECK_PROMPT,
    CORE_SEED_PROMPT,
    FIRST_CHAPTER_DRAFT_PROMPT,
    NEXT_CHAPTER_DRAFT_PROMPT,
    PLOT_ARCHITECTURE_PROMPT,
    WORLD_BUILDING_PROMPT,
)
from src.core.state import StateManager

logger = logging.getLogger(__name__)


class NovelPipeline:
    """小说生成管线，管理四步生成流程"""

    def __init__(
        self,
        llm: BaseLLMAdapter,
        embedding: BaseEmbeddingAdapter | None = None,
        vectorstore: FAISSVectorStore | None = None,
        state_manager: StateManager | None = None,
        on_progress: Callable[[str, float], Awaitable[None]] | None = None,
    ) -> None:
        self.llm = llm
        self.embedding = embedding
        self.vectorstore = vectorstore
        self.state_manager = state_manager or StateManager(
            llm=llm, embedding=embedding, vectorstore=vectorstore
        )
        self.on_progress = on_progress
        self.stage = PipelineStage.IDLE
        self.setting: NovelSetting | None = None
        self.directory: ChapterDirectory | None = None
        self._word_count: int = 3000

    async def generate_settings(
        self,
        topic: str,
        genre: str,
        num_chapters: int,
        word_count: int,
        user_guidance: str = "",
    ) -> NovelSetting:
        """
        步骤1：生成小说设定
        包括核心种子、角色动力学、世界观、情节架构
        """
        self.stage = PipelineStage.GENERATING_SETTINGS
        self._word_count = word_count
        await self._report_progress("正在生成核心种子...", 0.0)

        # 生成核心种子（雪花写作法第一步）
        seed_prompt = CORE_SEED_PROMPT.format(
            topic=topic,
            genre=genre,
            number_of_chapters=num_chapters,
            word_number=word_count,
        )
        core_seed = await self.llm.invoke(seed_prompt)

        # 生成角色动力学（角色弧光模型）
        await self._report_progress("正在生成角色设定...", 0.2)
        char_prompt = CHARACTER_DYNAMICS_PROMPT.format(
            user_guidance=user_guidance,
            core_seed=core_seed,
        )
        char_text = await self.llm.invoke(char_prompt)
        characters = self._parse_characters(char_text)

        # 生成世界观（三维度交织法）
        await self._report_progress("正在构建世界观...", 0.4)
        world_prompt = WORLD_BUILDING_PROMPT.format(
            user_guidance=user_guidance,
            core_seed=core_seed,
        )
        world_text = await self.llm.invoke(world_prompt)
        world_building = self._parse_world_building(world_text)

        # 生成情节架构（三幕式悬念）
        await self._report_progress("正在设计情节架构...", 0.6)
        plot_prompt = PLOT_ARCHITECTURE_PROMPT.format(
            user_guidance=user_guidance,
            core_seed=core_seed,
            character_dynamics=char_text,
            world_building=world_text,
        )
        plot_text = await self.llm.invoke(plot_prompt)
        plot_architecture = self._parse_plot_architecture(plot_text)

        self.setting = NovelSetting(
            core_seed=core_seed,
            characters=characters,
            world_building=world_building,
            plot_architecture=plot_architecture,
        )
        self.stage = PipelineStage.SETTINGS_DONE
        await self._report_progress("小说设定生成完成", 1.0)
        return self.setting

    async def generate_directory(
        self,
        num_chapters: int,
        user_guidance: str = "",
    ) -> ChapterDirectory:
        """
        步骤2：生成章节目录
        为每章生成标题、定位、作用、悬念、伏笔等信息
        """
        self.stage = PipelineStage.GENERATING_DIRECTORY
        await self._report_progress("正在生成章节目录...", 0.0)

        novel_architecture = self._format_setting()

        prompt = CHAPTER_BLUEPRINT_PROMPT.format(
            number_of_chapters=num_chapters,
            user_guidance=user_guidance,
            novel_architecture=novel_architecture,
        )
        text = await self.llm.invoke(prompt)
        entries = self._parse_directory(text)

        self.directory = ChapterDirectory(entries=entries)
        self.stage = PipelineStage.DIRECTORY_DONE
        await self._report_progress("章节目录生成完成", 1.0)
        return self.directory

    async def generate_chapter_draft(
        self,
        chapter_num: int,
        user_guidance: str = "",
    ) -> ChapterDraft:
        """
        步骤3：生成章节草稿
        根据上下文（摘要、角色状态、知识库）生成章节内容
        """
        self.stage = PipelineStage.GENERATING_CHAPTER
        entry = self._get_chapter_entry(chapter_num)
        await self._report_progress(
            f"正在生成第{chapter_num}章《{entry.title}》...", 0.0
        )

        # 获取生成所需的上下文
        context = await self.state_manager.get_context_for_chapter(
            chapter_num=chapter_num,
            chapter_entry=entry,
            user_guidance=user_guidance,
        )

        # 根据章节号选择不同的提示词模板
        if chapter_num == 1:
            prompt = self._build_first_chapter_prompt(entry, user_guidance)
        else:
            prompt = await self._build_next_chapter_prompt(entry, context, user_guidance)

        content = await self.llm.invoke(prompt)
        word_count = len(content)

        draft = ChapterDraft(
            number=chapter_num,
            title=entry.title,
            content=content,
            word_count=word_count,
        )
        self.stage = PipelineStage.CHAPTER_DRAFT
        await self._report_progress(f"第{chapter_num}章草稿生成完成", 1.0)
        return draft

    async def finalize_chapter(self, chapter_num: int, draft: ChapterDraft) -> None:
        """
        步骤4：定稿章节
        更新全局摘要、角色状态、向量库
        """
        self.stage = PipelineStage.FINALIZING
        await self._report_progress(f"正在定稿第{chapter_num}章...", 0.0)

        entry = self._get_chapter_entry(chapter_num)
        await self.state_manager.update_after_chapter(
            chapter_num=chapter_num,
            chapter_text=draft.content,
            chapter_entry=entry,
        )

        self.stage = PipelineStage.CHAPTER_DONE
        await self._report_progress(f"第{chapter_num}章定稿完成", 1.0)

    async def check_consistency(self, chapter_num: int) -> ConsistencyReport:
        """
        一致性检查
        检测角色、情节、世界观是否存在矛盾
        """
        entry = self._get_chapter_entry(chapter_num)
        await self._report_progress(
            f"正在检查第{chapter_num}章一致性...", 0.0
        )

        context = await self.state_manager.get_context_for_chapter(
            chapter_num=chapter_num,
            chapter_entry=entry,
        )

        chapter_text = self.state_manager.state.chapter_summaries.get(chapter_num, "")
        char_state = self._format_character_state_for_check(context)

        prompt = CONSISTENCY_CHECK_PROMPT.format(
            chapter_text=chapter_text,
            global_summary=context.global_summary,
            character_state=char_state,
        )
        result = await self.llm.invoke(prompt)
        issues = self._parse_consistency_issues(result, chapter_num)

        report = ConsistencyReport(
            issues=issues,
            passed=len(issues) == 0,
        )
        await self._report_progress("一致性检查完成", 1.0)
        return report

    async def _report_progress(self, message: str, progress: float) -> None:
        """报告生成进度"""
        if self.on_progress:
            result = self.on_progress(message, progress)
            if asyncio.iscoroutine(result):
                await result

    def _get_chapter_entry(self, chapter_num: int) -> ChapterEntry:
        """从目录中获取指定章节的条目"""
        if self.directory is None:
            raise ValueError("章节目录尚未生成")
        for entry in self.directory.entries:
            if entry.number == chapter_num:
                return entry
        raise ValueError(f"第{chapter_num}章不在目录中")

    def _format_setting(self) -> str:
        """将小说设定格式化为文本，用于生成目录"""
        if self.setting is None:
            return ""
        parts: list[str] = []
        parts.append(f"核心种子：\n{self.setting.core_seed}")
        if self.setting.characters:
            parts.append("\n角色：")
            for c in self.setting.characters:
                parts.append(f"  - {c.name}：{c.background}")
        if self.setting.world_building:
            wb = self.setting.world_building
            parts.append(
                f"\n世界观：\n  物理维度：{wb.physical_dimension}\n"
                f"  社会维度：{wb.social_dimension}\n"
                f"  隐喻维度：{wb.metaphor_dimension}"
            )
        if self.setting.plot_architecture:
            pa = self.setting.plot_architecture
            parts.append(
                f"\n情节架构：\n  第一幕：{pa.act_one}\n"
                f"  第二幕：{pa.act_two}\n"
                f"  第三幕：{pa.act_three}"
            )
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # 角色解析（修复：避免把角色卡片内子标签当成新角色）
    # ------------------------------------------------------------------

    # 已知垃圾标题关键词（角色卡片内部的子标签，不是角色名）
    _JUNK_KEYWORDS = (
        "驱动力", "弧线", "秘密", "弱点", "关系", "网络",
        "追求", "渴望", "需求", "背景", "外貌", "简介",
        "表面", "深层", "灵魂", "初始", "触发", "蜕变",
        "最终", "合作", "背叛", "冲突", "价值观", "标签",
        "基本信息", "动力", "发展", "核心", "冲突",
    )

    def _parse_characters(self, text: str) -> list[CharacterProfile]:
        """解析 LLM 返回的角色文本，提取角色档案"""
        characters: list[CharacterProfile] = []

        # 策略1：按 ### 角色名 级别的 Markdown 标题分块（# 数量 <= 3）
        blocks = re.split(r"\n(?=#{1,3}\s+\S)", text)

        # 策略2：按 **角色名** 独占一行的粗体标题分块
        # 要求 **xxx** 是行的主内容，且标题长度 <= 30（排除子标签）
        if len(blocks) <= 1:
            blocks = re.split(r"\n(?=\*\*[^*]{1,30}\*\*\s*$)", text, flags=re.MULTILINE)

        # 策略3：英文格式 "Character N:"
        if len(blocks) <= 1:
            blocks = re.split(r"\n(?=Character\s*\d+[:\s])", text, flags=re.IGNORECASE)

        # 策略4：中文 "姓名：" 或 "角色名：" 开头的行
        if len(blocks) <= 1:
            blocks = re.split(r"\n(?=(?:姓名|角色名?)[:：])", text)

        for block in blocks:
            block = block.strip()
            if not block or len(block) < 50:
                # 过短的块通常是碎片
                continue

            first_line = block.split("\n")[0].strip().strip("*#").strip()

            # 跳过垃圾标题
            if any(kw in first_line for kw in self._JUNK_KEYWORDS):
                continue

            # 提取角色名（支持中英文）
            name_match = re.search(
                r"(?:Name|Character|姓名|角色)[:\s：]*(.+?)(?:\n|$)", block, re.IGNORECASE
            )
            if not name_match:
                if first_line and len(first_line) < 30:
                    name = first_line
                else:
                    continue
            else:
                name = name_match.group(1).strip()

            # 二次检查：角色名不应包含垃圾关键词
            if any(kw in name for kw in self._JUNK_KEYWORDS):
                continue
            # 角色名不应包含 **（markdown 残留）
            name = name.strip("*").strip()
            if not name:
                continue

            def extract(pattern: str, default: str = "") -> str:
                m = re.search(pattern, block, re.IGNORECASE)
                return m.group(1).strip() if m else default

            age_str = extract(r"(?:Age|年龄)[:\s：]*(\d+)", "0")
            try:
                age = int(age_str)
            except ValueError:
                age = 0

            characters.append(
                CharacterProfile(
                    name=name,
                    background=extract(r"(?:Background|背景)[:\s：]*(.+?)(?:\n|$)"),
                    appearance=extract(r"(?:Appearance|外貌)[:\s：]*(.+?)(?:\n|$)"),
                    gender=extract(r"(?:Gender|性别)[:\s：]*(.+?)(?:\n|$)"),
                    age=age,
                    occupation=extract(r"(?:Occupation|职业)[:\s：]*(.+?)(?:\n|$)"),
                    secret=extract(r"(?:Secret|秘密)[:\s：]*(.+?)(?:\n|$)"),
                    surface_desire=extract(r"(?:Surface\s*[Dd]esire|表面追求)[:\s：]*(.+?)(?:\n|$)"),
                    deep_desire=extract(r"(?:Deep\s*[Dd]esire|深层渴望)[:\s：]*(.+?)(?:\n|$)"),
                    soul_need=extract(r"(?:Soul\s*[Nn]eed|灵魂需求)[:\s：]*(.+?)(?:\n|$)"),
                    arc=extract(r"(?:Character\s*)?(?:Arc|弧线)[:\s：]*(.+?)(?:\n|$)"),
                )
            )

        logger.debug(f"解析到 {len(characters)} 个角色")
        return characters

    # ------------------------------------------------------------------
    # 世界观解析（修复：使用 re.split 避免内容重复）
    # ------------------------------------------------------------------

    def _parse_world_building(self, text: str) -> WorldBuilding:
        """解析 LLM 返回的世界观文本，使用 split 避免前瞻导致的内容重复"""
        # 按维度标题分块
        dim_pattern = r"(?=(?:#{1,3}\s*)?(?:物理维度|Physical|社会维度|Social|隐喻维度|Metaphor)[\s]*[:：—–—–-])"
        parts = re.split(dim_pattern, text, flags=re.IGNORECASE)

        physical = ""
        social = ""
        metaphor = ""

        for part in parts:
            part_stripped = part.strip()
            if not part_stripped:
                continue
            # 提取该维度标题之后的内容
            content_match = re.search(
                r"(?:#{1,3}\s*)?(?:物理维度|Physical)[\s]*[:：—–—–-]+([\s\S]*+)",
                part_stripped, re.IGNORECASE,
            )
            if content_match:
                physical = content_match.group(1).strip()
                continue
            content_match = re.search(
                r"(?:#{1,3}\s*)?(?:社会维度|Social)[\s]*[:：—–—–-]+([\s\S]*+)",
                part_stripped, re.IGNORECASE,
            )
            if content_match:
                social = content_match.group(1).strip()
                continue
            content_match = re.search(
                r"(?:#{1,3}\s*)?(?:隐喻维度|Metaphor)[\s]*[:：—–—–-]+([\s\S]*+)",
                part_stripped, re.IGNORECASE,
            )
            if content_match:
                metaphor = content_match.group(1).strip()

        return WorldBuilding(
            physical_dimension=physical,
            social_dimension=social,
            metaphor_dimension=metaphor,
        )

    # ------------------------------------------------------------------
    # 情节架构解析（修复：使用 re.split 避免内容重复）
    # ------------------------------------------------------------------

    def _parse_plot_architecture(self, text: str) -> PlotArchitecture:
        """解析 LLM 返回的情节架构文本，使用 split 避免前瞻导致的内容重复"""
        # 按幕标题分块
        act_pattern = r"(?=(?:#{1,3}\s*)?(?:第一幕|Act\s*One|第二幕|Act\s*Two|第三幕|Act\s*Three)[\s]*[:：—–—–-])"
        parts = re.split(act_pattern, text, flags=re.IGNORECASE)

        act_one = ""
        act_two = ""
        act_three = ""

        for part in parts:
            part_stripped = part.strip()
            if not part_stripped:
                continue
            content_match = re.search(
                r"(?:#{1,3}\s*)?(?:第一幕|Act\s*One)[\s]*[:：—–—–-]+([\s\S]*+)",
                part_stripped, re.IGNORECASE,
            )
            if content_match:
                act_one = content_match.group(1).strip()
                continue
            content_match = re.search(
                r"(?:#{1,3}\s*)?(?:第二幕|Act\s*Two)[\s]*[:：—–—–-]+([\s\S]*+)",
                part_stripped, re.IGNORECASE,
            )
            if content_match:
                act_two = content_match.group(1).strip()
                continue
            content_match = re.search(
                r"(?:#{1,3}\s*)?(?:第三幕|Act\s*Three)[\s]*[:：—–—–-]+([\s\S]*+)",
                part_stripped, re.IGNORECASE,
            )
            if content_match:
                act_three = content_match.group(1).strip()

        return PlotArchitecture(
            act_one=act_one,
            act_two=act_two,
            act_three=act_three,
        )

    # ------------------------------------------------------------------
    # 章节目录解析
    # ------------------------------------------------------------------

    def _parse_directory(self, text: str) -> list[ChapterEntry]:
        """解析 LLM 返回的章节目录文本"""
        entries: list[ChapterEntry] = []
        # 按章节分块（支持中英文）
        blocks = re.split(r"(?=(?:第\d+章|Chapter\s*\d+))", text)
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            # 提取章节号
            num_match = re.search(r"(?:第|Chapter\s*)(\d+)", block, re.IGNORECASE)
            if not num_match:
                continue
            number = int(num_match.group(1))

            def extract(pattern: str, default: str = "") -> str:
                m = re.search(pattern, block, re.IGNORECASE)
                return m.group(1).strip() if m else default

            def extract_int(pattern: str, default: int = 0) -> int:
                m = re.search(pattern, block, re.IGNORECASE)
                if m:
                    try:
                        return int(m.group(1))
                    except ValueError:
                        return default
                return default

            entries.append(
                ChapterEntry(
                    number=number,
                    title=extract(r"(?:Title|标题)[:\s：]*(.+?)(?:\n|$)", f"第{number}章"),
                    role=extract(r"(?:Role|本章定位)[:\s：]*(.+?)(?:\n|$)"),
                    purpose=extract(r"(?:Purpose|核心作用)[:\s：]*(.+?)(?:\n|$)"),
                    suspense_level=extract_int(r"(?:Suspense\s*[Ll]evel|悬念密度)[:\s：]*(\d+)", 5),
                    foreshadowing=extract(r"(?:Foreshadowing|伏笔操作|伏笔设计)[:\s：]*(.+?)(?:\n|$)"),
                    twist_level=extract_int(
                        r"(?:Plot\s*)?(?:Twist\s*[Ll]evel|认知颠覆)[:\s：]*(\d+)", 1
                    ),
                    summary=extract(r"(?:Summary|本章简述)[:\s：]*(.+?)(?:\n|$)"),
                )
            )
        return entries

    def _parse_consistency_issues(
        self, text: str, chapter: int
    ) -> list[ConsistencyIssue]:
        """解析一致性检查结果"""
        issues: list[ConsistencyIssue] = []
        json_match = re.search(r"\[.*\]", text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                for item in data:
                    issues.append(
                        ConsistencyIssue(
                            severity=item.get("severity", "info"),
                            category=item.get("category", "unknown"),
                            description=item.get("description", ""),
                            chapter=chapter,
                            location=item.get("location", ""),
                        )
                    )
            except json.JSONDecodeError:
                pass
        return issues

    def _build_first_chapter_prompt(
        self, entry: ChapterEntry, user_guidance: str
    ) -> str:
        """构建第一章的生成提示词"""
        setting_text = self._format_setting()
        return FIRST_CHAPTER_DRAFT_PROMPT.format(
            novel_number=entry.number,
            chapter_title=entry.title,
            chapter_role=entry.role,
            chapter_purpose=entry.purpose,
            suspense_level=entry.suspense_level,
            foreshadowing=entry.foreshadowing,
            plot_twist_level=entry.twist_level,
            chapter_summary=entry.summary,
            characters_involved="",
            key_items="",
            scene_location="",
            time_constraint="",
            novel_setting=setting_text,
            word_number=self._word_count,
            user_guidance=user_guidance,
        )

    async def _build_next_chapter_prompt(
        self,
        entry: ChapterEntry,
        context: Any,
        user_guidance: str,
    ) -> str:
        """构建后续章节的生成提示词"""
        next_entry = None
        if self.directory:
            for e in self.directory.entries:
                if e.number == entry.number + 1:
                    next_entry = e
                    break

        char_state_text = self._format_character_state_for_check(context)
        filtered_context = "\n".join(context.relevant_history) if context.relevant_history else ""

        return NEXT_CHAPTER_DRAFT_PROMPT.format(
            novel_number=entry.number,
            chapter_title=entry.title,
            global_summary=context.global_summary,
            previous_chapter_excerpt=context.previous_chapter_text[:1000],
            character_state=char_state_text,
            short_summary=context.chapter_entry.summary if context.chapter_entry else "",
            chapter_role=entry.role,
            chapter_purpose=entry.purpose,
            suspense_level=entry.suspense_level,
            foreshadowing=entry.foreshadowing,
            plot_twist_level=entry.twist_level,
            chapter_summary=entry.summary,
            word_number=self._word_count,
            characters_involved="",
            key_items="",
            scene_location="",
            time_constraint="",
            next_chapter_number=next_entry.number if next_entry else 0,
            next_chapter_title=next_entry.title if next_entry else "",
            next_chapter_role=next_entry.role if next_entry else "",
            next_chapter_purpose=next_entry.purpose if next_entry else "",
            next_chapter_suspense_level=next_entry.suspense_level if next_entry else 0,
            next_chapter_foreshadowing=next_entry.foreshadowing if next_entry else "",
            next_chapter_plot_twist_level=next_entry.twist_level if next_entry else 0,
            next_chapter_summary=next_entry.summary if next_entry else "",
            filtered_context=filtered_context,
            user_guidance=user_guidance,
        )

    def _format_character_state_for_check(self, context: Any) -> str:
        """将角色状态格式化为文本，用于一致性检查"""
        if not context.character_states:
            return "暂无角色状态信息"
        lines: list[str] = []
        for name, state in context.character_states.items():
            if isinstance(state, str):
                # 纯文本格式（新格式）
                lines.append(state)
            elif isinstance(state, dict):
                # 兼容旧的 dict 格式
                lines.append(f"[{name}]")
                items = state.get("items", [])
                abilities = state.get("abilities", [])
                lines.append(f"  物品：{', '.join(items) or '无'}")
                lines.append(f"  能力：{', '.join(abilities) or '无'}")
                lines.append(f"  身体状态：{state.get('physical_state', '未知')}")
                lines.append(f"  心理状态：{state.get('mental_state', '未知')}")
                rels = state.get("relationships", {})
                for other, rel in rels.items():
                    lines.append(f"  与{other}的关系：{rel}")
            lines.append("")
        return "\n".join(lines)
