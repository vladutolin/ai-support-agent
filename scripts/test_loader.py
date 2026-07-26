from rag.loader import load_and_split

if __name__ == "__main__":
    chunks = load_and_split()
    print("\n--- Пример первого чанка ---")
    print(chunks[0].page_content)
    print("\nМетаданные:", chunks[0].metadata)
    print("-------------------------------")
    print("\nМетаданные:", chunks[15].page_content)