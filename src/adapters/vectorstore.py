# -*- coding: utf-8 -*-
"""
FAISS 向量存储
==============
基于 FAISS 的本地向量数据库，用于语义检索
使用 asyncio.to_thread() 避免阻塞事件循环
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import faiss
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """搜索结果"""
    text: str          # 匹配的文本
    score: float       # 相似度分数
    metadata: dict[str, Any] = field(default_factory=dict)  # 元数据


class FAISSVectorStore:
    """基于 FAISS 的向量存储，支持持久化"""

    def __init__(self, dimension: int = 1536, index_path: str = "data/vectorstore") -> None:
        self.dimension = dimension          # 向量维度
        self.index_path = index_path        # 索引存储路径
        self._index: faiss.IndexFlatIP | None = None
        self._texts: list[str] = []         # 存储的文本列表
        self._metadatas: list[dict[str, Any]] = []  # 元数据列表

    def _get_index(self) -> faiss.IndexFlatIP:
        """获取或加载 FAISS 索引"""
        if self._index is not None:
            return self._index

        index_file = os.path.join(self.index_path, "index.faiss")
        meta_file = os.path.join(self.index_path, "meta.json")

        if os.path.exists(index_file) and os.path.exists(meta_file):
            # 从磁盘加载已有索引
            self._index = faiss.read_index(index_file)
            with open(meta_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                self._texts = data["texts"]
                self._metadatas = data["metadatas"]
            logger.debug(f"已加载 FAISS 索引，共 {self._index.ntotal} 条向量")
        else:
            # 创建新索引
            os.makedirs(self.index_path, exist_ok=True)
            self._index = faiss.IndexFlatIP(self.dimension)
            self._texts = []
            self._metadatas = []

        return self._index

    def _save_index(self) -> None:
        """保存索引到磁盘"""
        if self._index is None:
            return
        os.makedirs(self.index_path, exist_ok=True)
        index_file = os.path.join(self.index_path, "index.faiss")
        meta_file = os.path.join(self.index_path, "meta.json")
        faiss.write_index(self._index, index_file)
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump({"texts": self._texts, "metadatas": self._metadatas}, f, ensure_ascii=False)

    def _sync_add_texts(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]] | None,
    ) -> None:
        """同步：添加文本和向量"""
        if not texts:
            return

        vectors = np.array(embeddings, dtype=np.float32)
        actual_dim = vectors.shape[1]

        # 如果索引未创建或维度不匹配，用实际维度重建
        if self._index is None or self._index.d != actual_dim:
            if self._index is not None and self._index.d != actual_dim:
                logger.warning(
                    f"向量维度不匹配（索引: {self._index.d}，实际: {actual_dim}），重建索引"
                )
                self._index = None
                self._texts = []
                self._metadatas = []
            self.dimension = actual_dim
            os.makedirs(self.index_path, exist_ok=True)
            self._index = faiss.IndexFlatIP(actual_dim)

        faiss.normalize_L2(vectors)  # 归一化用于余弦相似度
        self._index.add(vectors)

        self._texts.extend(texts)
        if metadatas is not None:
            self._metadatas.extend(metadatas)
        else:
            self._metadatas.extend([{} for _ in texts])

        self._save_index()

    async def add_texts(
        self,
        texts: list[str],
        embeddings: list[list[float]] | None = None,
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """添加文本和对应的向量到存储（异步，不阻塞事件循环）"""
        if not texts or not embeddings:
            return
        await asyncio.to_thread(self._sync_add_texts, texts, embeddings, metadatas)

    def _sync_search(
        self,
        embedding: list[float],
        k: int,
    ) -> list[SearchResult]:
        """同步：搜索最相似的 k 个文本"""
        index = self._get_index()
        if index.ntotal == 0:
            return []

        query_vector = np.array([embedding], dtype=np.float32)
        faiss.normalize_L2(query_vector)

        k = min(k, index.ntotal)
        scores, indices = index.search(query_vector, k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._texts):
                continue
            results.append(
                SearchResult(
                    text=self._texts[idx],
                    score=float(score),
                    metadata=self._metadatas[idx],
                )
            )
        return results

    async def search(
        self,
        query: str,
        embedding: list[float] | None = None,
        k: int = 4,
    ) -> list[SearchResult]:
        """搜索最相似的 k 个文本（异步，不阻塞事件循环）"""
        if embedding is None:
            return []
        return await asyncio.to_thread(self._sync_search, embedding, k)

    def clear(self) -> None:
        """清空向量存储"""
        self._index = None
        self._texts = []
        self._metadatas = []

        index_file = os.path.join(self.index_path, "index.faiss")
        meta_file = os.path.join(self.index_path, "meta.json")
        if os.path.exists(index_file):
            os.remove(index_file)
        if os.path.exists(meta_file):
            os.remove(meta_file)
