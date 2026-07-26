from rag.retriever import search_documents, format_context
import os


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    query = "Расскажи про аванс"
    results = search_documents(query)
    print(format_context(results))