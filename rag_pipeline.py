import os

from openai import OpenAI
from weaviate import WeaviateClient

from prompts import SYSTEM, context_prompt
from retriever import retrieve
from schemas import Answer, Draft, SearchHit, Source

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


def ask(client: WeaviateClient, question: str, top_k: int = 3) -> Answer:
    hits = retrieve(client, question, top_k)
    if not hits:
        return Answer(answer=NO_ANSWER, sources=[])
    draft = generate(question, hits)
    sources = []
    for citation in draft.sources:
        if not 1 <= citation.id <= len(hits):
            return Answer(answer=NO_ANSWER, sources=[])
        hit = hits[citation.id - 1]
        sources.append(Source(
            source_name=hit.source_name, chunk_id=hit.chunk_id,
            distance=hit.distance, quote=citation.quote,
        ))
    if not sources or not draft.answer.strip():
        return Answer(answer=NO_ANSWER, sources=[])
    return Answer(answer=draft.answer.strip(), sources=sources)
