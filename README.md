# Retrieval-augmented generation with open-source large language models

## Prerequisites

- Python **3.10 – 3.12**
- [uv](https://docs.astral.sh/uv/) (recommended) or `pip`
- Either:
  - [Ollama](https://ollama.com/) (works on CPU or integrated GPUs—no NVIDIA GPU required) or [vLLM](https://docs.vllm.ai/), **or**
  - An NVIDIA GPU with >= 8–12 GB VRAM for local 4-bit HuggingFace inference (originally tested on Ubuntu 22.04 / WSL2 with an RTX 3060 12 GB).

## Setup

Using [uv](https://docs.astral.sh/uv/):

```bash
# Default: lean CPU PyTorch (no ~2.5 GB NVIDIA CUDA libraries)
uv sync

# NVIDIA CUDA GPU (installs CUDA 12.4 PyTorch, bitsandbytes, and nvidia-ml-py):
uv sync --no-group cpu --group cuda

# Intel Arc GPU (installs Intel XPU PyTorch):
uv sync --no-group cpu --group xpu
```

Or using the exported `requirements.txt` with [pip](https://pip.pypa.io/en/stable/):

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

## Configuration (LLM Backends)

Copy `.env.example` to `.env` if you want to customize settings. By default (`RAG_LLM_BACKEND=auto`), `rag_demo` automatically selects:

- **OpenAI-compatible API (Ollama)** on non-CUDA machines (`http://localhost:11434/v1`, model `mistral`). Pull a model once with `ollama pull mistral` and ensure `ollama serve` is running.
- **Local HuggingFace 4-bit** on CUDA GPUs (`mistralai/Mistral-7B-Instruct-v0.2` via `bitsandbytes`, or a local checkout from `resources/download_model.sh`).
- **vLLM** by setting `RAG_LLM_BACKEND=openai`, `RAG_OPENAI_BASE_URL=http://localhost:8000/v1`, and `RAG_OPENAI_MODEL=mistralai/Mistral-7B-Instruct-v0.2` (see `resources/vllm/plugin-redoc-0.yaml` for the OpenAPI spec).

```python
from rag_demo import RAGSettings, build_llm, build_rag_chain, build_vectorstore, load_and_split_pdf

settings = RAGSettings()  # reads RAG_* env vars / .env
chunks = load_and_split_pdf("resources/data/docs/lufthansa-abb-07-2021-en.pdf")
retriever = build_vectorstore(chunks, settings).as_retriever(search_kwargs={"k": settings.retriever_k})
chain = build_rag_chain(retriever, build_llm(settings), settings)
print(chain.invoke("Can I get a refund for a lost ticket?"))
```

## Testing

```bash
uv run pytest
```

## Presentation

Each of the notebooks can be rendered as slides in a browser; e.g., for `notebooks/00_introduction.ipynb`:

```bash
uv run jupyter nbconvert notebooks/00_introduction.ipynb --to slides --post serve
```

This will open a browser window with the notebook rendered as slides.

## References

- <https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview>
- <https://python.langchain.com/docs/tutorials/rag/>
- instruct model: <https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2>
- quantized instruct model: <https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-AWQ>
- base model: <https://huggingface.co/mistralai/Mistral-7B-v0.1>
- quantized base model: <https://huggingface.co/TheBloke/Mistral-7B-v0.1-AWQ>
- vllm: <https://docs.vllm.ai/>
- autoawq:
  - <https://docs.vllm.ai/en/latest/quantization/auto_awq.html>
  - <https://github.com/casper-hansen/AutoAWQ>
- <https://huggingface.co/TheBloke/SciPhi-Self-RAG-Mistral-7B-32k-AWQ>
- <https://github.com/oobabooga/text-generation-webui>
- <https://medium.com/@thakermadhav/build-your-own-rag-with-mistral-7b-and-langchain-97d0c92fa146>
- <https://redis.io/docs/get-started/vector-database/>
- <https://github.com/facebookresearch/faiss/wiki>
- <https://github.com/TimDettmers/bitsandbytes>
- <https://www.youtube.com/watch?v=IxrlHAJtqKE>
- <https://research.ibm.com/blog/retrieval-augmented-generation-RAG>
- NLP Course: <https://huggingface.co/learn/nlp-course/chapter1/1>
- Quantization: <https://huggingface.co/docs/transformers/main_classes/quantization>
- Tokenizer: <https://huggingface.co/docs/transformers/main_classes/tokenizer>
- <https://python.langchain.com/docs/integrations/vectorstores/faiss/>
- <https://python.langchain.com/docs/integrations/document_loaders/pypdfloader/>
- <https://openai.com/blog/introducing-text-and-code-embeddings>

## Papers

- RAG: <https://arxiv.org/abs/2005.11401v4>
- MistralAI paper: <https://arxiv.org/pdf/2310.06825.pdf>
- OpenAI Text embeddings paper: <https://arxiv.org/abs/2201.10005>
- Similarity search: <https://arxiv.org/abs/1702.08734>
