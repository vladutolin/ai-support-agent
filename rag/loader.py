import os
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from config.settings import DOCS_PATH
import re
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def clean_text(text: str) -> str:
    """Убирает лишние пустые строки и пробелы, которые ломают чанкинг."""
    text = re.sub(r'\n{2,}', '\n\n', text)   # 3+ переноса подряд -> один пустой абзац
    text = re.sub(r'[ \t]+', ' ', text)       # множественные пробелы/табы -> один пробел
    text = re.sub(r' *\n *', '\n', text)      # пробелы вокруг переносов
    return text.strip()


def load_raw_documents(docs_path: str = DOCS_PATH) -> list[Document]:
    documents = []
    docs_dir = Path(docs_path)

    if not docs_dir.exists():
        raise FileNotFoundError("Папка не найдена")

    for file_path in docs_dir.iterdir():
        if file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())
        elif file_path.suffix.lower() == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
            documents.extend(loader.load())
        else:
            print(f"Неверный формат файла")

    for doc in documents:
        doc.page_content = clean_text(doc.page_content)

    print(f"Загружено {len(documents)} документов (страниц/файлов) из {docs_path}")
    return documents


def split_into_chunks(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP, #separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Получено {len(chunks)} чанков")
    return chunks


def load_and_split(docs_path: str = DOCS_PATH) -> list[Document]:
    raw_docs = load_raw_documents(docs_path)
    return split_into_chunks(raw_docs)