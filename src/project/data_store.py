# -*- coding: utf-8 -*-
"""
小说数据持久化
==============
保存/加载小说设定、目录、章节内容
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional

from src.core.models import (
    ChapterDirectory,
    ChapterEntry,
    ChapterDraft,
    CharacterProfile,
    NovelSetting,
    PlotArchitecture,
    WorldBuilding,
)

logger = logging.getLogger(__name__)


class NovelDataStore:
    """小说数据存储 - 负责持久化小说设定、目录、章节"""

    def __init__(self, project_dir: str):
        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(parents=True, exist_ok=True)

    @property
    def setting_path(self) -> Path:
        return self.project_dir / "setting.json"

    @property
    def directory_path(self) -> Path:
        return self.project_dir / "directory.json"

    @property
    def chapters_dir(self) -> Path:
        return self.project_dir / "chapters"

    def _ensure_chapters_dir(self):
        self.chapters_dir.mkdir(exist_ok=True)

    # ============ 设定保存/加载 ============

    def save_setting(self, setting: NovelSetting):
        """保存小说到文件"""
        data = {
            "core_seed": setting.core_seed,
            "characters": [
                {
                    "name": c.name,
                    "background": c.background,
                    "appearance": c.appearance,
                    "gender": c.gender,
                    "age": c.age,
                    "occupation": c.occupation,
                    "secret": c.secret,
                    "surface_desire": c.surface_desire,
                    "deep_desire": c.deep_desire,
                    "soul_need": c.soul_need,
                    "arc": c.arc,
                    "relationships": c.relationships,
                }
                for c in setting.characters
            ],
            "world_building": {
                "physical_dimension": setting.world_building.physical_dimension if setting.world_building else "",
                "social_dimension": setting.world_building.social_dimension if setting.world_building else "",
                "metaphor_dimension": setting.world_building.metaphor_dimension if setting.world_building else "",
            },
            "plot_architecture": {
                "act_one": setting.plot_architecture.act_one if setting.plot_architecture else "",
                "act_two": setting.plot_architecture.act_two if setting.plot_architecture else "",
                "act_three": setting.plot_architecture.act_three if setting.plot_architecture else "",
            },
        }
        with open(self.setting_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_setting(self) -> Optional[NovelSetting]:
        """从文件加载小说设定"""
        if not self.setting_path.exists():
            return None

        try:
            with open(self.setting_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            characters = [
                CharacterProfile(
                    name=c.get("name", ""),
                    background=c.get("background", ""),
                    appearance=c.get("appearance", ""),
                    gender=c.get("gender", ""),
                    age=c.get("age", 0),
                    occupation=c.get("occupation", ""),
                    secret=c.get("secret", ""),
                    surface_desire=c.get("surface_desire", ""),
                    deep_desire=c.get("deep_desire", ""),
                    soul_need=c.get("soul_need", ""),
                    arc=c.get("arc", ""),
                    relationships=c.get("relationships", {}),
                )
                for c in data.get("characters", [])
            ]

            wb_data = data.get("world_building", {})
            world_building = WorldBuilding(
                physical_dimension=wb_data.get("physical_dimension", ""),
                social_dimension=wb_data.get("social_dimension", ""),
                metaphor_dimension=wb_data.get("metaphor_dimension", ""),
            )

            pa_data = data.get("plot_architecture", {})
            plot_architecture = PlotArchitecture(
                act_one=pa_data.get("act_one", ""),
                act_two=pa_data.get("act_two", ""),
                act_three=pa_data.get("act_three", ""),
            )

            return NovelSetting(
                core_seed=data.get("core_seed", ""),
                characters=characters,
                world_building=world_building,
                plot_architecture=plot_architecture,
            )
        except Exception as e:
            logger.warning("加载设定失败: %s", e)
            return None

    # ============ 目录保存/加载 ============

    def save_directory(self, directory: ChapterDirectory):
        """保存章节目录到文件"""
        data = {
            "entries": [
                {
                    "number": e.number,
                    "title": e.title,
                    "role": e.role,
                    "purpose": e.purpose,
                    "suspense_level": e.suspense_level,
                    "foreshadowing": e.foreshadowing,
                    "twist_level": e.twist_level,
                    "summary": e.summary,
                }
                for e in directory.entries
            ]
        }
        with open(self.directory_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_directory(self) -> Optional[ChapterDirectory]:
        """从文件加载章节目录"""
        if not self.directory_path.exists():
            return None

        try:
            with open(self.directory_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            entries = [
                ChapterEntry(
                    number=e.get("number", 0),
                    title=e.get("title", ""),
                    role=e.get("role", ""),
                    purpose=e.get("purpose", ""),
                    suspense_level=e.get("suspense_level", 0),
                    foreshadowing=e.get("foreshadowing", ""),
                    twist_level=e.get("twist_level", 0),
                    summary=e.get("summary", ""),
                )
                for e in data.get("entries", [])
            ]

            return ChapterDirectory(entries=entries)
        except Exception as e:
            logger.warning("加载目录失败: %s", e)
            return None

    # ============ 章节保存/加载 ============

    def save_chapter(self, chapter_num: int, content: str):
        """保存章节内容到文件"""
        self._ensure_chapters_dir()
        chapter_path = self.chapters_dir / f"chapter_{chapter_num}.txt"
        with open(chapter_path, "w", encoding="utf-8") as f:
            f.write(content)

    def load_chapter(self, chapter_num: int) -> Optional[str]:
        """从文件加载章节内容"""
        chapter_path = self.chapters_dir / f"chapter_{chapter_num}.txt"
        if not chapter_path.exists():
            return None

        try:
            with open(chapter_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            logger.warning("加载第%d章失败: %s", chapter_num, e)
            return None

    def load_all_chapters(self) -> dict[int, str]:
        """加载所有章节内容"""
        chapters = {}
        if not self.chapters_dir.exists():
            return chapters

        for file_path in self.chapters_dir.glob("chapter_*.txt"):
            try:
                num = int(file_path.stem.split("_")[1])
                with open(file_path, "r", encoding="utf-8") as f:
                    chapters[num] = f.read()
            except (ValueError, IndexError):
                continue
        return chapters

    def has_chapter(self, chapter_num: int) -> bool:
        """检查章节是否存在"""
        chapter_path = self.chapters_dir / f"chapter_{chapter_num}.txt"
        return chapter_path.exists()

    # ============ 状态保存/加载 ============

    def save_state(self, state_data: dict):
        """保存全局状态（摘要、角色状态等）"""
        state_path = self.project_dir / "state.json"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state_data, f, ensure_ascii=False, indent=2)

    def load_state(self) -> Optional[dict]:
        """加载全局状态"""
        state_path = self.project_dir / "state.json"
        if not state_path.exists():
            return None

        try:
            with open(state_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("加载状态失败: %s", e)
            return None
