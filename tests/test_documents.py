from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from chunking import make_chunks, split_text
from loader import load_documents


class DocumentTests(TestCase):
    def test_clean_text_and_keep_source(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "empty.txt").write_text("\n   ", encoding="utf-8")
            (folder / "notes.txt").write_text("  А   Б\n\n\tВ  ", encoding="utf-8-sig")
            docs = load_documents(folder)

        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].text, "А Б\nВ")
        chunks = make_chunks(docs)
        self.assertEqual([c.chunk_id for c in chunks], [1, 2])
        self.assertEqual(chunks[1].source_name, "notes.txt")
        self.assertEqual(chunks[1].document_id, "notes")

    def test_empty_directory(self):
        with TemporaryDirectory() as name, self.assertRaises(ValueError):
            load_documents(Path(name))

    def test_overlap_keeps_complete_sentence(self):
        chunks = list(split_text("Первое. Ещё. Третье.", max_chars=12))
        self.assertEqual(chunks, ["Первое. Ещё.", "Ещё. Третье."])

    def test_long_text_without_spaces(self):
        text = "а" * 850
        chunks = list(split_text(text))
        self.assertEqual([len(c) for c in chunks], [160, 160, 160, 160, 160, 50])
        self.assertEqual("".join(chunks), text)
