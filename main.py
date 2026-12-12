import argparse
import logging

import weaviate

from chunking import make_chunks
from loader import load_documents
from retriever import retrieve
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
    search = commands.add_parser("search", help="найти фрагменты по вопросу")
    search.add_argument("question", type=str.strip)
    search.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    if args.command == "search" and (not args.question or args.k < 1):
        parser.error("Укажите непустой вопрос и положительное значение -k")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.command == "preview":
        preview()
        return

    with weaviate.connect_to_local() as client:
        if args.command == "index":
            count = index_chunks(client, make_chunks(load_documents()))
            print(f"Фрагментов в Weaviate: {count}")
        else:
            for hit in retrieve(client, args.question, args.k):
                print(f"{hit.source_name}#{hit.chunk_id}  distance={hit.distance:.3f}")
                print(hit.text)


if __name__ == "__main__":
    main()
