"""LLM factory supporting OpenAI-compatible servers (Ollama / vLLM) and local 4-bit HuggingFace."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.runnables import Runnable

from rag_demo.config import RAGSettings

if TYPE_CHECKING:
    from langchain_huggingface import HuggingFacePipeline
    from langchain_openai import ChatOpenAI


def _build_openai_llm(settings: RAGSettings) -> ChatOpenAI:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        temperature=settings.temperature,
        max_tokens=settings.max_new_tokens,
        top_p=settings.top_p,
    )


def _build_huggingface_llm(settings: RAGSettings) -> HuggingFacePipeline:
    import torch
    import transformers
    from langchain_huggingface import HuggingFacePipeline

    model_name_or_path = settings.resolve_hf_model()
    has_cuda = bool(torch.cuda.is_available())

    quantization_config = None
    if settings.use_4bit:
        if not has_cuda:
            raise RuntimeError(
                "4-bit bitsandbytes quantization requires a CUDA GPU. "
                "Set RAG_LLM_BACKEND=openai (e.g. Ollama or vLLM) or RAG_USE_4BIT=false."
            )
        compute_dtype = getattr(torch, settings.bnb_4bit_compute_dtype)
        quantization_config = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=settings.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=settings.use_double_quant,
        )

    model_kwargs = {"quantization_config": quantization_config}
    if has_cuda:
        model_kwargs["device_map"] = "auto"

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        **model_kwargs,
    )

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    pipe = transformers.pipeline(
        model=model,
        tokenizer=tokenizer,
        task="text-generation",
        temperature=settings.temperature,
        top_p=settings.top_p,
        repetition_penalty=settings.repetition_penalty,
        return_full_text=False,
        max_new_tokens=settings.max_new_tokens,
        do_sample=settings.temperature > 0,
        pad_token_id=tokenizer.eos_token_id,
    )
    return HuggingFacePipeline(pipeline=pipe)


def build_llm(settings: RAGSettings | None = None) -> Runnable:
    """Instantiate the configured LLM backend."""
    cfg = settings or RAGSettings()
    backend = cfg.resolve_llm_backend()
    if backend == "openai":
        return _build_openai_llm(cfg)
    if backend == "huggingface":
        return _build_huggingface_llm(cfg)
    raise ValueError(f"Unsupported llm_backend: {backend!r}")
