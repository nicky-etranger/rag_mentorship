import os
from pathlib import Path
from unittest import TestCase, skipUnless

import weaviate

from rag_pipeline import MAX_DISTANCE
from retriever import retrieve


@skipUnless(os.getenv("TEST_WEAVIATE") == "1", "Нужны Weaviate, Ollama и демо-индекс")
class RetrievalTests(TestCase):
    def test_demo_questions(self):
        questions = (Path(__file__).parents[1] / "demo.txt").read_text(encoding="utf-8").splitlines()
        expected = [
            "открываются в 10:00",
            "850 рублей",
            "восемь человек и стоит 950 рублей",
            "за три часа",
            "18 рублей",
            "номер ячейки и время оплаты",
            "до 18:00 накануне",
            "залог 500 рублей",
            "250 рублей",
            "120 рублей",
        ]
        with weaviate.connect_to_local() as client:
            for question, fact in zip(questions[:10], expected, strict=True):
                with self.subTest(question=question):
                    hits = retrieve(client, question)
                    self.assertTrue(hits)
                    self.assertIn(fact, hits[0].text)
                    self.assertLessEqual(hits[0].distance, MAX_DISTANCE)
            for question in questions[10:13]:
                with self.subTest(question=question):
                    hits = retrieve(client, question)
                    self.assertTrue(all(hit.distance > MAX_DISTANCE for hit in hits))
