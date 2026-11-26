"""Document loading, FAISS indexing, prompt construction, and LCEL RAG chain."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_demo.config import RAGSettings

SYSTEM_INSTRUCTIONS = (
    "Answer the question using only the provided context. "
    "If the context does not contain enough information, state that clearly instead of guessing."
)

HF_PROMPT_TEMPLATE = (
    f"[INST] {SYSTEM_INSTRUCTIONS}\n\nContext:\n{{context}}\n\nQuestion: {{question}} [/INST]\n"
)


def load_and_split_pdf(
    pdf_path: str | Path,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Load a PDF file and split it into overlapping text chunks."""
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def build_vectorstore(
    documents: list[Document],
    settings: RAGSettings | None = None,
) -> FAISS:
    """Embed documents with Sentence-Transformers and store them in FAISS."""
    cfg = settings or RAGSettings()
    embeddings = HuggingFaceEmbeddings(model_name=cfg.resolve_embedding_model())
    return FAISS.from_documents(documents, embeddings)


def format_docs(docs: Iterable[Document]) -> str:
    """Format retrieved LangChain Document objects with page annotations."""
    formatted: list[str] = []
    for doc in docs:
        page = doc.metadata.get("page")
        prefix = f"[Page {page + 1}] " if isinstance(page, int) else ""
        formatted.append(f"{prefix}{doc.page_content.strip()}")
    return "\n\n".join(formatted)


def build_rag_chain(
    retriever: BaseRetriever,
    llm: Runnable,
    settings: RAGSettings | None = None,
) -> Runnable:
    """Compose a modern LCEL RAG chain tailored to the configured LLM backend."""
    cfg = settings or RAGSettings()
    if cfg.resolve_llm_backend() == "openai":
        prompt: Runnable = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_INSTRUCTIONS),
                ("human", "Context:\n{context}\n\nQuestion: {question}"),
            ]
        )
    else:
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=HF_PROMPT_TEMPLATE,
        )

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
