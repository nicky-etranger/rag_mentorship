from unittest import TestCase
from unittest.mock import Mock, patch

from rag_pipeline import NO_ANSWER, ask
from schemas import Citation, Draft, SearchHit


class PipelineTests(TestCase):
    def setUp(self):
        self.client = Mock()
        self.hit = SearchHit(
            document_id="access",
            source_name="access.txt",
            chunk_id=2,
            text="Вход со двора. Лифт справа.",
            distance=0.15,
        )

    @patch("rag_pipeline.generate")
    @patch("rag_pipeline.retrieve")
    def test_empty_or_weak_context_skips_generation(self, retrieve, generate):
        weak = self.hit.model_copy(update={"distance": 0.99})
        for hits in ([], [weak]):
            retrieve.return_value = hits
            result = ask(self.client, "Сколько стоит кофе?")
            self.assertEqual(result.answer, NO_ANSWER)
            self.assertFalse(result.sources)
        generate.assert_not_called()

    @patch("rag_pipeline.generate")
    @patch("rag_pipeline.retrieve")
    def test_only_cited_hits_become_sources(self, retrieve, generate):
        other = self.hit.model_copy(update={"chunk_id": 1, "distance": 0.12})
        weak = self.hit.model_copy(update={"distance": 0.99})
        retrieve.return_value = [other, self.hit, weak]
        generate.return_value = Draft(answer="Справа.", sources=[Citation(id=2, quote="Лифт справа.")])
        result = ask(self.client, "Где лифт?")
        generate.assert_called_once_with("Где лифт?", [other, self.hit])
        self.assertEqual(result.answer, "Справа.")
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(result.sources[0].chunk_id, 2)
        self.assertEqual(result.sources[0].quote, "Лифт справа.")

    @patch("rag_pipeline.generate")
    @patch("rag_pipeline.retrieve")
    def test_unsupported_answer_is_rejected(self, retrieve, generate):
        retrieve.return_value = [self.hit]
        for sources in (
            [],
            [Citation(id=7, quote="Лифт справа.")],
            [Citation(id=1, quote="Кофе есть.")],
        ):
            generate.return_value = Draft(answer="Есть.", sources=sources)
            result = ask(self.client, "Есть кофе?")
            self.assertEqual(result.answer, NO_ANSWER)
            self.assertFalse(result.sources)
