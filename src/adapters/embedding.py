from abc import ABC, abstractmethod
import logging
from typing import Any

from src.core.models import EmbeddingConfig

logger = logging.getLogger(__name__)


class BaseEmbeddingAdapter(ABC):
    """Base class for all embedding adapters."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents."""

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query."""


class OpenAIEmbeddingAdapter(BaseEmbeddingAdapter):
    """Adapter for OpenAI-compatible embedding APIs."""

    def __init__(self, config: EmbeddingConfig) -> None:
        super().__init__(config)
        import openai

        self._client = openai.AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        response = await self._client.embeddings.create(
            model=self.config.model_name,
            input=texts,
        )
        return [item.embedding for item in response.data]

    async def embed_query(self, query: str) -> list[float]:
        response = await self._client.embeddings.create(
            model=self.config.model_name,
            input=[query],
        )
        return response.data[0].embedding


class OllamaEmbeddingAdapter(BaseEmbeddingAdapter):
    """Adapter for Ollama embedding API."""

    def __init__(self, config: EmbeddingConfig) -> None:
        super().__init__(config)
        import httpx

        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            timeout=300,
        )

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = []
        for text in texts:
            response = await self._client.post(
                "/api/embeddings",
                json={"model": self.config.model_name, "prompt": text},
            )
            response.raise_for_status()
            embeddings.append(response.json()["embedding"])
        return embeddings

    async def embed_query(self, query: str) -> list[float]:
        response = await self._client.post(
            "/api/embeddings",
            json={"model": self.config.model_name, "prompt": query},
        )
        response.raise_for_status()
        return response.json()["embedding"]


class LocalEmbeddingAdapter(BaseEmbeddingAdapter):
    """基于 sentence-transformers 的本地 Embedding 适配器。
    无需外部服务或 API，模型在首次 embed 调用时延迟加载。
    相同模型名只加载一次，后续复用缓存。
    """

    # 类级别模型缓存：{model_name: SentenceTransformer}
    _model_cache: dict[str, Any] = {}

    def __init__(self, config: EmbeddingConfig) -> None:
        super().__init__(config)
        self._model_name = config.model_name or "all-MiniLM-L6-v2"
        self._model: Any = None

        # 仅检查包是否安装，不加载模型
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            raise ImportError(
                "使用本地 Embedding 需要安装 sentence-transformers。\n"
                "请运行: pip install sentence-transformers"
            )

    def _ensure_model(self) -> Any:
        """延迟加载模型，首次调用时才真正加载到内存"""
        if self._model is not None:
            return self._model

        if self._model_name not in self._model_cache:
            from sentence_transformers import SentenceTransformer
            logger.info(f"正在加载本地 Embedding 模型: {self._model_name}")
            self._model_cache[self._model_name] = SentenceTransformer(self._model_name)
            logger.info(f"模型加载完成")
        else:
            logger.info(f"复用已缓存的 Embedding 模型: {self._model_name}")

        self._model = self._model_cache[self._model_name]
        return self._model

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        import asyncio
        return await asyncio.to_thread(self._encode, texts)

    async def embed_query(self, query: str) -> list[float]:
        import asyncio
        result = await asyncio.to_thread(self._encode, [query])
        return result[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        """同步编码方法（在线程中执行，首次调用时加载模型）"""
        model = self._ensure_model()
        embeddings = model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()


class EmbeddingAdapterFactory:
    """Factory for creating embedding adapters."""

    _registry: dict[str, type[BaseEmbeddingAdapter]] = {}

    @classmethod
    def register(cls, provider: str, adapter_cls: type[BaseEmbeddingAdapter]) -> None:
        """Register an adapter class for a provider."""
        cls._registry[provider] = adapter_cls

    @classmethod
    def create(cls, config: EmbeddingConfig) -> BaseEmbeddingAdapter:
        """Create an adapter instance from config."""
        adapter_cls = cls._registry.get(config.provider)
        if adapter_cls is None:
            raise ValueError(f"Unknown provider: {config.provider}")
        return adapter_cls(config)


EmbeddingAdapterFactory.register("openai", OpenAIEmbeddingAdapter)
EmbeddingAdapterFactory.register("ollama", OllamaEmbeddingAdapter)
EmbeddingAdapterFactory.register("local", LocalEmbeddingAdapter)
