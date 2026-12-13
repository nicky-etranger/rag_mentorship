from pydantic import BaseModel, Field


class Document(BaseModel):
    document_id: str
    source_name: str
    text: str


class Chunk(Document):
    chunk_id: int


class SearchHit(Chunk):
    distance: float


class Citation(BaseModel):
    id: int = Field(ge=1, strict=True)
    quote: str


class Draft(BaseModel):
    answer: str
    sources: list[Citation]


class Source(BaseModel):
    source_name: str
    chunk_id: int
    distance: float
    quote: str


class Answer(BaseModel):
    answer: str
    sources: list[Source]
