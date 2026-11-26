"""Tests for LLM factory supporting OpenAI-compatible and local HuggingFace backends."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_openai import ChatOpenAI

from rag_demo import config
from rag_demo.config import RAGSettings
from rag_demo.llm import build_llm


def test_build_openai_llm():
    settings = RAGSettings(
        _env_file=None,
        llm_backend="openai",
        openai_base_url="http://localhost:11434/v1",
        openai_api_key="test-key",
        openai_model="mistral",
        temperature=0.1,
        max_new_tokens=256,
        top_p=0.85,
    )

    llm = build_llm(settings)

    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "mistral"
    assert llm.openai_api_base == "http://localhost:11434/v1"
    assert llm.temperature == 0.1
    assert llm.max_tokens == 256
    assert llm.top_p == 0.85


def test_build_llm_auto_defaults_to_openai_without_cuda(monkeypatch):
    monkeypatch.setattr(config, "_has_cuda", lambda: False)
    settings = RAGSettings(_env_file=None, llm_backend="auto")

    llm = build_llm(settings)

    assert isinstance(llm, ChatOpenAI)
    assert llm.openai_api_base == "http://localhost:11434/v1"
    assert llm.model_name == "mistral"


def test_build_huggingface_llm_with_4bit(monkeypatch):
    fake_model = MagicMock(name="model")
    fake_tokenizer = SimpleNamespace(pad_token=None, eos_token="</s>", eos_token_id=2)
    fake_pipeline_obj = MagicMock(name="pipeline")
    captured = {}

    def fake_bnb_config(**kwargs):
        captured["bnb_kwargs"] = kwargs
        return SimpleNamespace(**kwargs)

    def fake_from_pretrained_model(model_name, **kwargs):
        captured["model_name"] = model_name
        captured["model_kwargs"] = kwargs
        return fake_model

    def fake_from_pretrained_tokenizer(model_name):
        captured["tokenizer_model_name"] = model_name
        return fake_tokenizer

    def fake_pipeline(**kwargs):
        captured["pipeline_kwargs"] = kwargs
        return fake_pipeline_obj

    class DummyHFPipeline:
        def __init__(self, pipeline):
            self.pipeline = pipeline

    fake_torch = SimpleNamespace(
        bfloat16="bfloat16_dtype",
        cuda=SimpleNamespace(is_available=lambda: True),
    )
    fake_transformers = SimpleNamespace(
        BitsAndBytesConfig=fake_bnb_config,
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=fake_from_pretrained_model),
        AutoTokenizer=SimpleNamespace(from_pretrained=fake_from_pretrained_tokenizer),
        pipeline=fake_pipeline,
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(
        sys.modules,
        "langchain_huggingface",
        SimpleNamespace(HuggingFacePipeline=DummyHFPipeline),
    )

    settings = RAGSettings(
        _env_file=None,
        llm_backend="huggingface",
        use_4bit=True,
        temperature=0.2,
        max_new_tokens=128,
    )

    result = build_llm(settings)

    assert isinstance(result, DummyHFPipeline)
    assert result.pipeline is fake_pipeline_obj
    assert captured["model_name"] == settings.hf_model_id
    assert captured["model_kwargs"]["device_map"] == "auto"
    assert captured["bnb_kwargs"]["load_in_4bit"] is True
    assert captured["bnb_kwargs"]["bnb_4bit_quant_type"] == "nf4"
    assert captured["bnb_kwargs"]["bnb_4bit_compute_dtype"] == "bfloat16_dtype"
    assert captured["bnb_kwargs"]["bnb_4bit_use_double_quant"] is True
    assert fake_tokenizer.pad_token == "</s>"
    assert fake_tokenizer.padding_side == "right"
    assert captured["pipeline_kwargs"]["return_full_text"] is False
    assert captured["pipeline_kwargs"]["do_sample"] is True
    assert captured["pipeline_kwargs"]["pad_token_id"] == 2


def test_build_huggingface_llm_4bit_without_cuda_raises(monkeypatch):
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "langchain_huggingface",
        SimpleNamespace(HuggingFacePipeline=MagicMock()),
    )

    settings = RAGSettings(_env_file=None, llm_backend="huggingface", use_4bit=True)

    with pytest.raises(RuntimeError, match="4-bit bitsandbytes quantization requires a CUDA GPU"):
        build_llm(settings)


def test_build_huggingface_llm_without_4bit(monkeypatch):
    captured = {}
    fake_tokenizer = SimpleNamespace(pad_token="<pad>", eos_token="</s>", eos_token_id=2)

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    fake_transformers = SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(
            from_pretrained=lambda model_name, **kwargs: captured.update(kwargs) or MagicMock()
        ),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda model_name: fake_tokenizer),
        pipeline=lambda **kwargs: MagicMock(),
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(
        sys.modules,
        "langchain_huggingface",
        SimpleNamespace(HuggingFacePipeline=lambda pipeline: pipeline),
    )

    settings = RAGSettings(
        _env_file=None, llm_backend="huggingface", use_4bit=False, temperature=0.0
    )
    build_llm(settings)

    assert captured["quantization_config"] is None
    assert "device_map" not in captured


def test_build_llm_invalid_backend():
    settings = RAGSettings(_env_file=None)
    object.__setattr__(settings, "llm_backend", "invalid")

    with pytest.raises(ValueError, match="Unsupported llm_backend"):
        build_llm(settings)
