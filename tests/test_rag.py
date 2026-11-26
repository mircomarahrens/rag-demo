"""Tests for PDF chunking, FAISS retrieval, formatting, and LCEL RAG chains."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import ChatPromptValue, StringPromptValue
from langchain_core.runnables import RunnableLambda

from rag_demo.config import RAGSettings
from rag_demo.rag import (
    build_rag_chain,
    build_vectorstore,
    format_docs,
    load_and_split_pdf,
)

SAMPLE_PDF = (
    Path(__file__).resolve().parent.parent
    / "resources"
    / "data"
    / "docs"
    / "lufthansa-abb-07-2021-en.pdf"
)


class DeterministicKeywordEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for offline FAISS tests."""

    KEYWORDS = ("refund", "ticket", "lost", "baggage", "weather", "seat")

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        return [float(lower.count(kw)) for kw in self.KEYWORDS] + [0.01]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_format_docs_adds_one_based_pages_and_strips():
    docs = [
        Document(page_content="  First chunk.  ", metadata={"page": 0}),
        Document(page_content="Second chunk.\n", metadata={"page": 4}),
        Document(page_content="No page chunk.", metadata={}),
    ]

    formatted = format_docs(docs)

    assert formatted == "[Page 1] First chunk.\n\n[Page 5] Second chunk.\n\nNo page chunk."


def test_load_and_split_pdf_chunks_sample_document():
    chunks = load_and_split_pdf(SAMPLE_PDF, chunk_size=800, chunk_overlap=150)

    assert len(chunks) > 10
    assert all(len(c.page_content) <= 800 for c in chunks)
    assert all("page" in c.metadata for c in chunks)


def test_build_vectorstore_and_similarity_retrieval(monkeypatch):
    monkeypatch.setattr(
        "rag_demo.rag.HuggingFaceEmbeddings",
        lambda model_name: DeterministicKeywordEmbeddings(),
    )

    docs = [
        Document(page_content="Baggage weight limits apply to checked bags.", metadata={"page": 1}),
        Document(
            page_content="Lost ticket refund rules require proof of purchase.",
            metadata={"page": 9},
        ),
        Document(
            page_content="Seat selection opens 24 hours before departure.", metadata={"page": 3}
        ),
    ]

    vectorstore = build_vectorstore(docs, RAGSettings(_env_file=None))
    retrieved = vectorstore.as_retriever(search_kwargs={"k": 1}).invoke(
        "Can I get a refund for a lost ticket?"
    )

    assert len(retrieved) == 1
    assert "Lost ticket refund" in retrieved[0].page_content


def test_build_rag_chain_huggingface_prompt(monkeypatch):
    monkeypatch.setattr(
        "rag_demo.rag.HuggingFaceEmbeddings",
        lambda model_name: DeterministicKeywordEmbeddings(),
    )

    docs = [
        Document(
            page_content="A lost ticket may be eligible for a refund under Article 10.",
            metadata={"page": 11},
        )
    ]
    retriever = build_vectorstore(docs, RAGSettings(_env_file=None)).as_retriever(
        search_kwargs={"k": 1}
    )

    received_prompts = []

    def fake_hf_llm(prompt_value: StringPromptValue) -> str:
        received_prompts.append(prompt_value.to_string())
        return "Yes, under Article 10."

    settings = RAGSettings(_env_file=None, llm_backend="huggingface")
    chain = build_rag_chain(retriever, RunnableLambda(fake_hf_llm), settings)

    answer = chain.invoke("Can I get a refund for a lost ticket?")

    assert answer == "Yes, under Article 10."
    assert len(received_prompts) == 1
    assert "[INST]" in received_prompts[0]
    assert (
        "[Page 12] A lost ticket may be eligible for a refund under Article 10."
        in received_prompts[0]
    )


def test_build_rag_chain_openai_chat_prompt(monkeypatch):
    monkeypatch.setattr(
        "rag_demo.rag.HuggingFaceEmbeddings",
        lambda model_name: DeterministicKeywordEmbeddings(),
    )

    docs = [
        Document(
            page_content="A lost ticket may be eligible for a refund under Article 10.",
            metadata={"page": 11},
        )
    ]
    retriever = build_vectorstore(docs, RAGSettings(_env_file=None)).as_retriever(
        search_kwargs={"k": 1}
    )

    received_messages = []

    def fake_chat_llm(prompt_value: ChatPromptValue) -> AIMessage:
        received_messages.append(prompt_value.to_messages())
        return AIMessage(content="Yes, under Article 10.")

    settings = RAGSettings(_env_file=None, llm_backend="openai")
    chain = build_rag_chain(retriever, RunnableLambda(fake_chat_llm), settings)

    answer = chain.invoke("Can I get a refund for a lost ticket?")

    assert answer == "Yes, under Article 10."
    assert len(received_messages) == 1
    msgs = received_messages[0]
    assert msgs[0].type == "system"
    assert msgs[1].type == "human"
    assert (
        "[Page 12] A lost ticket may be eligible for a refund under Article 10." in msgs[1].content
    )
