from pathlib import Path

from schemas import Document

KNOWLEDGE_BASE = Path(__file__).parent / "knowledge_base"


def load_documents(directory: Path = KNOWLEDGE_BASE) -> list[Document]:
    documents = []
    for path in sorted(directory.glob("*.txt")):
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        text = "\n".join(" ".join(line.split()) for line in lines if line.strip())
        if text:
            documents.append(Document(document_id=path.stem, source_name=path.name, text=text))
    if not documents:
        raise ValueError(f"В {directory} нет непустых .txt файлов")
    return documents
