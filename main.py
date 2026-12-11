from chunking import make_chunks
from loader import load_documents


def preview():
    documents = load_documents()
    for doc in documents:
        print(f"{doc.source_name}: {len(doc.text)} символов")
    chunks = make_chunks(documents)
    print(f"Всего фрагментов: {len(chunks)}")
    for chunk in chunks[:3]:
        print(chunk.model_dump_json(indent=2))


if __name__ == "__main__":
    preview()
