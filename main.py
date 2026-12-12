import argparse
import logging

import weaviate

from chunking import make_chunks
from loader import load_documents
from weaviate_store import index_chunks


def preview():
    documents = load_documents()
    for doc in documents:
        print(f"{doc.source_name}: {len(doc.text)} символов")
    chunks = make_chunks(documents)
    print(f"Всего фрагментов: {len(chunks)}")
    for chunk in chunks[:3]:
        print(chunk.model_dump_json(indent=2))


def main():
    parser = argparse.ArgumentParser(description="База знаний коворкинга «Маяк»")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preview", help="показать документы и примеры фрагментов")
    commands.add_parser("index", help="обновить индекс Weaviate")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.command == "preview":
        preview()
        return

    with weaviate.connect_to_local() as client:
        count = index_chunks(client, make_chunks(load_documents()))
        print(f"Фрагментов в Weaviate: {count}")


if __name__ == "__main__":
    main()
