from itertools import batched

from openai import OpenAI

MODEL = "embeddinggemma"


def embed(texts: list[str]) -> list[list[float]]:
    vectors = []
    with OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama", timeout=90) as client:
        for batch in batched(texts, 8):
            response = client.embeddings.create(
                model=MODEL, input=list(batch), encoding_format="float"
            )
            vectors.extend(item.embedding for item in response.data)
    return vectors


def embed_documents(texts: list[str]) -> list[list[float]]:
    return embed([f"title: none | text: {text}" for text in texts])


def embed_query(question: str) -> list[float]:
    return embed([f"task: search result | query: {question}"])[0]
