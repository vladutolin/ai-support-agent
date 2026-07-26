from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import CHROMA_DB_PATH, EMBEDDING_MODEL

_embeddings = None
_vectorstore = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def build_vectorstore(chunks, persist_path: str = CHROMA_DB_PATH) -> Chroma:
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_path,
    )
    print(f"Векторная БД создана и сохранена в {persist_path}")
    return vectorstore


def load_vectorstore(persist_path: str = CHROMA_DB_PATH) -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        embeddings = get_embeddings()
        _vectorstore = Chroma(
            persist_directory=persist_path,
            embedding_function=embeddings,
        )
    return _vectorstore
