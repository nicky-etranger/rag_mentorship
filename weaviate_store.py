import logging
from uuid import NAMESPACE_URL, uuid5

from weaviate import WeaviateClient
from weaviate.classes.config import Configure, DataType, Property, VectorDistances
from weaviate.classes.data import DataObject
from weaviate.classes.query import MetadataQuery

from embedder import MODEL, embed_documents
from schemas import Chunk, SearchHit

COLLECTION = "MayakChunk"


def index_chunks(client: WeaviateClient, chunks: list[Chunk]) -> int:
    if not chunks:
        raise ValueError("Нет фрагментов для индексации")
    if not client.collections.exists(COLLECTION):
        client.collections.create(
            COLLECTION,
            vector_config=Configure.Vectors.self_provided(
                vector_index_config=Configure.VectorIndex.hnsw(
                    distance_metric=VectorDistances.COSINE
                )
            ),
            properties=[
                Property(name="document_id", data_type=DataType.TEXT),
                Property(name="source_name", data_type=DataType.TEXT),
                Property(name="chunk_id", data_type=DataType.INT),
                Property(name="text", data_type=DataType.TEXT),
            ],
        )

    collection = client.collections.use(COLLECTION)
    stored = {obj.uuid for obj in collection.iterator(return_properties=False)}
    wanted = {uuid5(NAMESPACE_URL, MODEL + chunk.model_dump_json()): chunk for chunk in chunks}
    new_ids = list(wanted.keys() - stored)
    stale_ids = stored - wanted.keys()
    if new_ids:
        vectors = embed_documents([wanted[uid].text for uid in new_ids])
        objects = [
            DataObject(uuid=uid, properties=wanted[uid].model_dump(), vector=vector)
            for uid, vector in zip(new_ids, vectors, strict=True)
        ]
        result = collection.data.insert_many(objects)
        if result.has_errors:
            raise RuntimeError(f"Ошибка индексации: {next(iter(result.errors.values())).message}")

    for uid in stale_ids:
        collection.data.delete_by_id(uid)
    count = collection.aggregate.over_all(total_count=True).total_count
    if count != len(wanted):
        raise RuntimeError(f"В Weaviate {count} фрагментов, ожидалось {len(wanted)}")
    logging.info("Добавлено: %d, удалено: %d", len(new_ids), len(stale_ids))
    return count


def nearest(client: WeaviateClient, vector: list[float], top_k: int) -> list[SearchHit]:
    if not client.collections.exists(COLLECTION):
        raise RuntimeError("Индекс не создан. Запустите python main.py index")
    collection = client.collections.use(COLLECTION)
    result = collection.query.near_vector(
        near_vector=vector, limit=top_k, return_metadata=MetadataQuery(distance=True)
    )
    return [SearchHit(**obj.properties, distance=obj.metadata.distance) for obj in result.objects]
