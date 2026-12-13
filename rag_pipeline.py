import logging
import os

from openai import OpenAI
from pydantic import ValidationError
from weaviate import WeaviateClient

from prompts import SYSTEM, context_prompt
from retriever import DEFAULT_TOP_K, retrieve
from schemas import Answer, Draft, SearchHit, Source

MAX_DISTANCE = 0.55
NO_ANSWER = "В базе знаний недостаточно информации для ответа."


def generate(question: str, hits: list[SearchHit]) -> Draft:
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("Задайте DEEPSEEK_API_KEY в .env или в окружении")
    with OpenAI(base_url="https://api.deepseek.com", api_key=key, timeout=30) as client:
        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": context_prompt(question, hits)},
            ],
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
            temperature=0,
            max_tokens=800,
        )
    return Draft.model_validate_json(response.choices[0].message.content or "")


def ask(client: WeaviateClient, question: str, top_k: int = DEFAULT_TOP_K) -> Answer:
    fallback = Answer(answer=NO_ANSWER, sources=[])
    hits = [hit for hit in retrieve(client, question, top_k) if hit.distance <= MAX_DISTANCE]
    logging.info("Прошли порог расстояния: %d", len(hits))
    if not hits:
        return fallback

    try:
        draft = generate(question, hits)
    except ValidationError:
        logging.warning("Модель вернула некорректный формат ответа")
        return fallback
    if not draft.answer.strip() or not draft.sources:
        return fallback

    sources = []
    for citation in draft.sources:
        if citation.id > len(hits):
            return fallback
        hit = hits[citation.id - 1]
        quote = citation.quote.strip()
        if not quote or quote not in hit.text:
            return fallback
        sources.append(
            Source(
                source_name=hit.source_name,
                chunk_id=hit.chunk_id,
                distance=hit.distance,
                quote=quote,
            )
        )
    return Answer(answer=draft.answer.strip(), sources=sources)
