"""Retrieval-augmented generation demo package."""

from rag_demo.config import RAGSettings
from rag_demo.gpu import print_gpu_utilization
from rag_demo.llm import build_llm
from rag_demo.rag import (
    build_rag_chain,
    build_vectorstore,
    format_docs,
    load_and_split_pdf,
)

__all__ = [
    "RAGSettings",
    "build_llm",
    "build_rag_chain",
    "build_vectorstore",
    "format_docs",
    "load_and_split_pdf",
    "print_gpu_utilization",
]
