from rag.loader import load_and_split
from rag.vectorstore import build_vectorstore

if __name__ == "__main__":
    chunks = load_and_split()
    build_vectorstore(chunks)
