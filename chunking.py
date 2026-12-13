import re
from collections.abc import Iterator
from textwrap import wrap

from schemas import Chunk, Document


def split_text(text: str, max_chars: int = 160) -> Iterator[str]:
    for paragraph in text.splitlines():
        chunk = previous = ""
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            for part in wrap(sentence, width=max_chars, break_on_hyphens=False):
                if chunk and len(chunk) + 1 + len(part) > max_chars:
                    yield chunk
                    chunk = previous if len(previous) + 1 + len(part) <= max_chars else ""
                chunk = f"{chunk} {part}".strip()
                previous = part
        if chunk:
            yield chunk


def make_chunks(documents: list[Document]) -> list[Chunk]:
    return [
        Chunk(document_id=doc.document_id, source_name=doc.source_name, chunk_id=i, text=text)
        for doc in documents
        for i, text in enumerate(split_text(doc.text), start=1)
    ]
