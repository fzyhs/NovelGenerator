# -*- coding: utf-8 -*-
"""
状态管理器
==========
维护小说全局状态：摘要、角色、向量库
"""

import logging

from src.adapters.embedding import BaseEmbeddingAdapter
from src.adapters.llm import BaseLLMAdapter
from src.adapters.vectorstore import FAISSVectorStore
from src.core.models import (
    ChapterContext,
    ChapterEntry,
    CharacterState,
    NovelState,
)
from src.core.prompts import CHAPTER_SUMMARY_PROMPT, SUMMARY_PROMPT, UPDATE_CHARACTER_STATE_PROMPT

logger = logging.getLogger(__name__)


class StateManager:
    """状态管理器 - 维护小说全局状态"""

    def __init__(
        self,
        state: NovelState | None = None,
        llm: BaseLLMAdapter | None = None,
        embedding: BaseEmbeddingAdapter | None = None,
        vectorstore: FAISSVectorStore | None = None,
    ) -> None:
        self.state = state or NovelState()
        self.llm = llm
        self.embedding = embedding
        self.vectorstore = vectorstore

    async def update_after_chapter(
        self,
        chapter_num: int,
        chapter_text: str,
        chapter_entry: ChapterEntry | None = None,
    ) -> None:
        """章节定稿后更新所有状态。
        三个独立的 LLM 调用并行执行以减少等待时间。
        单个任务失败不会影响其他任务。
        """
        import asyncio

        async def _safe_update_global():
            try:
                await self._update_global_summary(chapter_text)
            except Exception as e:
                logger.warning("更新全局摘要失败: %s", e)

        async def _safe_update_characters():
            try:
                await self._update_character_states(chapter_text)
            except Exception as e:
                logger.warning("更新角色状态失败: %s", e)

        async def _safe_update_vectorstore():
            try:
                await self._update_vectorstore(chapter_num, chapter_text)
            except Exception as e:
                logger.warning("更新向量库失败: %s", e)

        async def _safe_chapter_summary():
            try:
                return await self._generate_chapter_summary(chapter_text, chapter_entry)
            except Exception as e:
                logger.warning("生成章节摘要失败: %s", e)
                return ""

        # 并行执行四个独立任务
        results = await asyncio.gather(
            asyncio.create_task(_safe_update_global()),
            asyncio.create_task(_safe_update_characters()),
            asyncio.create_task(_safe_update_vectorstore()),
            asyncio.create_task(_safe_chapter_summary()),
        )

        # 保存章节摘要（结果在 gather 返回的第 4 项）
        self.state.chapter_summaries[chapter_num] = results[3] or ""

    async def get_context_for_chapter(
        self,
        chapter_num: int,
        chapter_entry: ChapterEntry | None = None,
        user_guidance: str = "",
    ) -> ChapterContext:
        """获取生成某章所需的全部上下文"""
        # 从向量库或关键词检索相关历史内容
        relevant_history: list[str] = []
        query_text = chapter_entry.summary if chapter_entry else ""

        if self.vectorstore and self.embedding and query_text:
            # 有 embedding + 向量库：使用语义检索
            query_embedding = await self.embedding.embed_query(query_text)
            results = await self.vectorstore.search(
                query=query_text,
                embedding=query_embedding,
                k=4,
            )
            relevant_history = [r.text for r in results]
        elif query_text and self.state.chapter_summaries:
            # 无 embedding：使用关键词匹配 fallback
            relevant_history = self._keyword_search(
                query=query_text,
                chapter_summaries=self.state.chapter_summaries,
                exclude_chapter=chapter_num,
                k=3,
            )

        # 获取前章摘要
        previous_chapter_text = ""
        if chapter_num > 1 and (chapter_num - 1) in self.state.chapter_summaries:
            previous_chapter_text = self.state.chapter_summaries[chapter_num - 1]

        # 角色状态：以纯文本方式传递
        character_states = {
            name: cs.raw_text
            for name, cs in self.state.characters.items()
        }

        return ChapterContext(
            global_summary=self.state.global_summary,
            character_states=character_states,
            relevant_history=relevant_history,
            previous_chapter_text=previous_chapter_text,
            plot_arcs=self.state.plot_arcs,
            chapter_entry=chapter_entry,
            user_guidance=user_guidance,
        )

    @staticmethod
    def _keyword_search(
        query: str,
        chapter_summaries: dict[int, str],
        exclude_chapter: int = 0,
        k: int = 3,
    ) -> list[str]:
        """基于关键词匹配的简单检索 fallback（无 embedding 时使用）。
        将查询文本拆分为中文二元组和英文单词，在章节摘要中匹配关键词频次，
        返回最相关的 k 条摘要。
        """
        import re

        # 提取关键词：中文取所有相邻的 2 字组合（bigram），英文取单词
        cn_chars = re.findall(r"[一-龥]", query)
        cn_bigrams = set()
        for i in range(len(cn_chars) - 1):
            cn_bigrams.add(cn_chars[i] + cn_chars[i + 1])
        en_words = set(re.findall(r"[a-zA-Z]{3,}", query.lower()))
        keywords = cn_bigrams | en_words

        if not keywords:
            # 没有有效关键词，返回最近的 k 章摘要
            recent = sorted(
                (ch for ch in chapter_summaries if ch != exclude_chapter and chapter_summaries[ch]),
                reverse=True,
            )
            return [chapter_summaries[ch] for ch in recent[:k]]

        # 对每个章节摘要计算关键词命中数
        scored: list[tuple[int, str]] = []
        for ch_num, summary in chapter_summaries.items():
            if ch_num == exclude_chapter or not summary:
                continue
            score = sum(1 for kw in keywords if kw in summary)
            if score > 0:
                scored.append((score, summary))

        # 按命中数降序排列，取前 k 条
        scored.sort(key=lambda x: x[0], reverse=True)
        if scored:
            return [summary for _, summary in scored[:k]]

        # 所有关键词都没匹配，fallback 返回最近的 k 章摘要
        recent = sorted(
            (ch for ch in chapter_summaries if ch != exclude_chapter and chapter_summaries[ch]),
            reverse=True,
        )
        return [chapter_summaries[ch] for ch in recent[:k]]

    async def _update_global_summary(self, chapter_text: str) -> None:
        """更新全局摘要"""
        if not self.llm:
            return
        prompt = SUMMARY_PROMPT.format(
            chapter_text=chapter_text,
            global_summary=self.state.global_summary,
        )
        self.state.global_summary = await self.llm.invoke(prompt)

    async def _update_character_states(self, chapter_text: str) -> None:
        """更新角色状态（纯文本方式 - LLM 直接更新树形文本）"""
        if not self.llm:
            return
        old_state = self._format_character_states()
        prompt = UPDATE_CHARACTER_STATE_PROMPT.format(
            chapter_text=chapter_text,
            old_state=old_state,
        )
        result = await self.llm.invoke(prompt)
        self._parse_character_states(result)

    async def _update_vectorstore(self, chapter_num: int, chapter_text: str) -> None:
        """更新向量库，将章节内容向量化存储"""
        if not self.vectorstore or not self.embedding:
            return
        chunks = self._split_text(chapter_text)
        embeddings = await self.embedding.embed_documents(chunks)
        metadatas = [{"chapter": chapter_num, "chunk": i} for i in range(len(chunks))]
        await self.vectorstore.add_texts(
            texts=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    async def _generate_chapter_summary(
        self,
        chapter_text: str,
        chapter_entry: ChapterEntry | None = None,
    ) -> str:
        """生成章节摘要"""
        if not self.llm:
            return ""
        next_num = (chapter_entry.number + 1) if chapter_entry else 0
        prompt = CHAPTER_SUMMARY_PROMPT.format(
            chapter_text=chapter_text,
            next_chapter_number=next_num,
            next_chapter_title="",
            next_chapter_summary="",
        )
        return await self.llm.invoke(prompt)

    def _format_character_states(self) -> str:
        """将角色状态格式化为树形文本（用于 LLM 提示词）"""
        lines: list[str] = []
        for name, cs in self.state.characters.items():
            if cs.raw_text:
                lines.append(cs.raw_text)
            else:
                lines.append(name + "：")
                lines.append("（暂无状态信息）")
            lines.append("")
        return "\n".join(lines)

    def _parse_character_states(self, text: str) -> None:
        """解析 LLM 返回的角色状态文本（纯文本树形格式）
        直接存储为 raw_text，不做正则解析。
        """
        # 按角色块分割：匹配 "角色名：" 或 "角色名\n" 开头的块
        # 树形格式以 ├── 和 └── 标识
        current_name: str | None = None
        current_lines: list[str] = []

        def _flush():
            if current_name and current_lines:
                raw = "\n".join(current_lines).strip()
                if current_name in self.state.characters:
                    self.state.characters[current_name].raw_text = raw
                else:
                    self.state.characters[current_name] = CharacterState(
                        name=current_name, raw_text=raw
                    )

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                if current_lines:
                    current_lines.append("")
                continue

            # 检测角色名行：不以 ├── └── │ 开头，且以 "：" 结尾或包含 "："
            is_tree_line = stripped.startswith("├") or stripped.startswith("└") or stripped.startswith("│")
            if not is_tree_line and ("：" in stripped[:20] or ":" in stripped[:15]):
                # 可能是角色名行
                potential_name = stripped.split("：")[0].split(":")[0].strip().strip("*#")
                # 确认不是标签行（标签通常较短且包含特定关键词）
                label_keywords = ("物品", "能力", "状态", "身体", "心理", "关系", "事件", "技能")
                if potential_name and not any(kw in potential_name for kw in label_keywords):
                    _flush()
                    current_name = potential_name
                    current_lines = [stripped]
                    continue

            if current_name:
                current_lines.append(stripped)

        _flush()
        logger.debug(f"解析到 {len(self.state.characters)} 个角色状态")

    @staticmethod
    def _split_text(text: str, chunk_size: int = 500) -> list[str]:
        """将文本分段，用于向量化存储"""
        # 按句子分割（支持中文句号）
        sentences = []
        for s in text.replace("。", "。\n").replace("！", "！\n").replace("？", "？\n").split("\n"):
            if s.strip():
                sentences.append(s.strip())

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for sentence in sentences:
            if current_len + len(sentence) > chunk_size and current:
                chunks.append("".join(current))
                current = [sentence]
                current_len = len(sentence)
            else:
                current.append(sentence)
                current_len += len(sentence)
        if current:
            chunks.append("".join(current))
        return chunks if chunks else [text]
