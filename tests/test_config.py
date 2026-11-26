"""Tests for RAGSettings configuration, backend auto-selection, and path resolution."""

from pathlib import Path

from rag_demo import config
from rag_demo.config import RAGSettings


def test_default_settings(monkeypatch):
    monkeypatch.delenv("RAG_LLM_BACKEND", raising=False)
    monkeypatch.delenv("RAG_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("RAG_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RAG_OPENAI_MODEL", raising=False)
    settings = RAGSettings(_env_file=None)

    assert settings.llm_backend == "auto"
    assert settings.openai_base_url == "http://localhost:11434/v1"
    assert settings.openai_api_key == "ollama"
    assert settings.openai_model == "mistral"
    assert settings.hf_model_id == "mistralai/Mistral-7B-Instruct-v0.2"
    assert settings.use_4bit is True
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 150
    assert settings.retriever_k == 4


def test_auto_backend_selection(monkeypatch):
    settings = RAGSettings(_env_file=None, llm_backend="auto")

    monkeypatch.setattr(config, "_has_cuda", lambda: False)
    assert settings.resolve_llm_backend() == "openai"

    monkeypatch.setattr(config, "_has_cuda", lambda: True)
    assert settings.resolve_llm_backend() == "huggingface"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("RAG_LLM_BACKEND", "openai")
    monkeypatch.setenv("RAG_OPENAI_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("RAG_OPENAI_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")
    monkeypatch.setenv("RAG_TEMPERATURE", "0.5")

    settings = RAGSettings(_env_file=None)

    assert settings.llm_backend == "openai"
    assert settings.resolve_llm_backend() == "openai"
    assert settings.openai_base_url == "http://localhost:8000/v1"
    assert settings.openai_model == "mistralai/Mistral-7B-Instruct-v0.2"
    assert settings.temperature == 0.5


def test_resolve_local_model_paths(tmp_path: Path):
    existing_model_dir = tmp_path / "Mistral-7B-Instruct-v0.2"
    existing_model_dir.mkdir()
    missing_embed_dir = tmp_path / "missing-embed"

    settings = RAGSettings(
        _env_file=None,
        hf_local_model_dir=existing_model_dir,
        local_embedding_dir=missing_embed_dir,
    )

    assert settings.resolve_hf_model() == str(existing_model_dir)
    assert settings.resolve_embedding_model() == settings.embedding_model
