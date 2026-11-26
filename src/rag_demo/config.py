"""Configuration for the RAG pipeline and selectable LLM backends."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


def _has_cuda() -> bool:
    """Return True when PyTorch detects an available CUDA GPU."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


class RAGSettings(BaseSettings):
    """Settings loaded from environment variables (prefixed with ``RAG_``) or ``.env``."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Backend selection:
    # - "auto" (default): uses local 4-bit HuggingFace on CUDA GPUs, otherwise OpenAI/Ollama
    # - "openai": OpenAI-compatible server (Ollama at :11434/v1 or vLLM at :8000/v1)
    # - "huggingface": local HuggingFace transformers pipeline
    llm_backend: Literal["auto", "openai", "huggingface"] = "auto"

    # OpenAI-compatible server settings (defaults to local Ollama; vLLM uses :8000/v1)
    openai_base_url: str = "http://localhost:11434/v1"
    openai_api_key: str = "ollama"
    openai_model: str = "mistral"

    # Local HuggingFace + bitsandbytes settings
    hf_model_id: str = "mistralai/Mistral-7B-Instruct-v0.2"
    hf_local_model_dir: Path | None = None
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    use_double_quant: bool = True

    # Shared generation parameters
    temperature: float = 0.2
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    max_new_tokens: int = 512

    # Embedding & retrieval settings
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2"
    local_embedding_dir: Path | None = None
    chunk_size: int = 800
    chunk_overlap: int = 150
    retriever_k: int = 4

    def resolve_llm_backend(self) -> Literal["openai", "huggingface"]:
        """Resolve ``"auto"`` to ``"huggingface"`` on CUDA systems or ``"openai"`` otherwise."""
        if self.llm_backend == "auto":
            return "huggingface" if _has_cuda() else "openai"
        return self.llm_backend

    def resolve_hf_model(self) -> str:
        """Return local model directory if present, otherwise the Hub model ID."""
        if self.hf_local_model_dir and self.hf_local_model_dir.exists():
            return str(self.hf_local_model_dir)
        return self.hf_model_id

    def resolve_embedding_model(self) -> str:
        """Return local embedding directory if present, otherwise the Hub model ID."""
        if self.local_embedding_dir and self.local_embedding_dir.exists():
            return str(self.local_embedding_dir)
        return self.embedding_model
