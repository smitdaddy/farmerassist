from pathlib import Path

import pytest

from rag.pipeline import RagPipeline


@pytest.fixture()
def empty_vector_store(tmp_path: Path):
    store_dir = tmp_path / "vector_store"
    store_dir.mkdir()
    return store_dir


def test_rag_pipeline_handles_missing_store(empty_vector_store, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_DIRECTORY", str(empty_vector_store))
    pipeline = RagPipeline(vector_store_dir=str(empty_vector_store))
    response = pipeline.query("How to irrigate wheat?")
    assert response.used_fallback is True
    assert "Vector store" in " ".join(response.warnings)
    assert response.sources == []
