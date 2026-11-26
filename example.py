from rag_demo import RAGSettings, build_llm, build_rag_chain, build_vectorstore, load_and_split_pdf

settings = RAGSettings()
chunks = load_and_split_pdf("resources/data/docs/lufthansa-abb-07-2021-en.pdf")
retriever = build_vectorstore(chunks, settings).as_retriever(search_kwargs={"k": settings.retriever_k})
chain = build_rag_chain(retriever, build_llm(settings), settings)
print(chain.invoke("Can I get a refund for a lost ticket?"))