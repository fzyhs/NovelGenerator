import os
import shutil
import pytest
import numpy as np

from src.adapters.vectorstore import FAISSVectorStore, SearchResult


TEST_INDEX_PATH = "data/test_vectorstore"


@pytest.fixture(autouse=True)
def cleanup():
    if os.path.exists(TEST_INDEX_PATH):
        shutil.rmtree(TEST_INDEX_PATH)
    yield
    if os.path.exists(TEST_INDEX_PATH):
        shutil.rmtree(TEST_INDEX_PATH)


def _random_embeddings(count: int, dim: int = 4) -> list[list[float]]:
    vecs = np.random.randn(count, dim).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return (vecs / norms).tolist()


@pytest.mark.asyncio
async def test_vectorstore_add_and_search():
    store = FAISSVectorStore(dimension=4, index_path=TEST_INDEX_PATH)

    texts = ["hello world", "foo bar", "machine learning", "deep learning"]
    embeddings = _random_embeddings(4)
    metadatas = [{"source": f"doc{i}"} for i in range(4)]

    await store.add_texts(texts, embeddings=embeddings, metadatas=metadatas)

    results = await store.search("query", embedding=embeddings[0], k=2)
    assert len(results) == 2
    assert isinstance(results[0], SearchResult)
    assert results[0].text == "hello world"
    assert results[0].score >= results[1].score
    assert results[0].metadata["source"] == "doc0"


@pytest.mark.asyncio
async def test_vectorstore_clear():
    store = FAISSVectorStore(dimension=4, index_path=TEST_INDEX_PATH)
    embeddings = _random_embeddings(2)
    await store.add_texts(["a", "b"], embeddings=embeddings)

    store.clear()
    results = await store.search("q", embedding=embeddings[0], k=2)
    assert results == []


@pytest.mark.asyncio
async def test_vectorstore_persistence():
    embeddings = _random_embeddings(2)
    store1 = FAISSVectorStore(dimension=4, index_path=TEST_INDEX_PATH)
    await store1.add_texts(["persist me", "and me"], embeddings=embeddings)

    store2 = FAISSVectorStore(dimension=4, index_path=TEST_INDEX_PATH)
    results = await store2.search("q", embedding=embeddings[0], k=2)
    assert len(results) == 2
    assert results[0].text == "persist me"


@pytest.mark.asyncio
async def test_vectorstore_empty_search():
    store = FAISSVectorStore(dimension=4, index_path=TEST_INDEX_PATH)
    results = await store.search("nothing", embedding=[0.1, 0.2, 0.3, 0.4], k=4)
    assert results == []
