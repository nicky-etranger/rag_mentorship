from pydantic import BaseModel


class Document(BaseModel):
    document_id: str
    source_name: str
    text: str


class Chunk(Document):
    chunk_id: int


class SearchHit(Chunk):
    distance: float
