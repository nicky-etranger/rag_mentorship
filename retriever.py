import logging

from weaviate import WeaviateClient

from embedder import embed_query
from schemas import SearchHit
from weaviate_store import nearest

DEFAULT_TOP_K = 2


def retrieve(client: WeaviateClient, question: str, top_k: int = DEFAULT_TOP_K) -> list[SearchHit]:
    hits = nearest(client, embed_query(question), top_k)
    logging.info("Найдено фрагментов: %d", len(hits))
    return hits
