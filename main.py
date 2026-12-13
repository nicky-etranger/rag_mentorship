import argparse
import logging

import weaviate
from dotenv import load_dotenv
from openai import APIError, APIStatusError
from weaviate.exceptions import WeaviateBaseError

from chunking import make_chunks
from loader import load_documents
from rag_pipeline import ask
from retriever import DEFAULT_TOP_K, retrieve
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
    for name, help_text in [("search", "найти фрагменты"), ("ask", "получить ответ с источниками")]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("question", type=str.strip)
        command.add_argument("-k", type=int, default=DEFAULT_TOP_K, help="число фрагментов для поиска")
    args = parser.parse_args()
    if args.command in ("search", "ask") and (not args.question or args.k < 1):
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
        elif args.command == "search":
            for hit in retrieve(client, args.question, args.k):
                print(f"{hit.source_name}#{hit.chunk_id}  distance={hit.distance:.3f}")
                print(hit.text)
        else:
            load_dotenv()
            result = ask(client, args.question, args.k)
            print(result.answer)
            for source in result.sources:
                print(f"{source.source_name}#{source.chunk_id}  distance={source.distance:.3f}")
                print(f"  {source.quote}")


if __name__ == "__main__":
    try:
        main()
    except APIStatusError as exc:
        raise SystemExit(f"{exc.request.url.host} вернул HTTP {exc.status_code} ({exc.code})")
    except APIError as exc:
        raise SystemExit(f"Ошибка подключения к {exc.request.url.host}")
    except WeaviateBaseError as exc:
        raise SystemExit(f"Ошибка Weaviate: {exc}")
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
