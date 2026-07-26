from rag.vectorstore import load_vectorstore


def search_documents(query: str, k: int = 4) -> list[dict]:
    vectorstore = load_vectorstore()
    results = vectorstore.similarity_search_with_score(query, k=k)

    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page"),
            "score": score,
        }
        for doc, score in results
    ]


def format_context(results: list[dict]) -> str:
    parts = []
    for i, r in enumerate(results, 1):
        source_info = f"{r['source']}" + (f", стр. {r['page']}" if r.get("page") is not None else "")
        parts.append(f"[Источник {i}: {source_info}]\n{r['content']}")
    return "\n\n".join(parts)

