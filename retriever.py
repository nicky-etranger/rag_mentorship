import logging

from weaviate import WeaviateClient

from embedder import embed_query
from schemas import SearchHit
from weaviate_store import nearest


def retrieve(client: WeaviateClient, question: str, top_k: int = 3) -> list[SearchHit]:
    hits = nearest(client, embed_query(question), top_k)
    logging.info("Найдено фрагментов: %d", len(hits))
    return hits
