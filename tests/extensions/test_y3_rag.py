import unittest

from interlock.extensions.y3_rag import (
    Document, DocumentStore, TFIDFRetriever, MockLLM, RAGAgent,
)
from interlock.extensions.y3_rag.document_store import seed_demo_docs


class TestDocumentStore(unittest.TestCase):
    def test_add_and_get(self):
        s = DocumentStore()
        s.add(Document(doc_id="X1", title="t", body="b"))
        self.assertEqual(s.get("X1").title, "t")
        self.assertEqual(len(s), 1)

    def test_seed(self):
        s = DocumentStore()
        seed_demo_docs(s)
        self.assertGreater(len(s), 3)


class TestRetriever(unittest.TestCase):
    def test_retrieve_relevant(self):
        s = DocumentStore()
        seed_demo_docs(s)
        r = TFIDFRetriever(s)
        # Query about vacuum should return VAC-related doc first
        results = r.retrieve("진공 누설 CVD 챔버", k=3)
        self.assertGreater(len(results), 0)
        top_doc = results[0][1]
        self.assertIn("vacuum", top_doc.tags + [top_doc.doc_id.lower()] + ["vacuum" if "VAC" in top_doc.doc_id else ""])

    def test_empty_query(self):
        s = DocumentStore()
        s.add(Document(doc_id="X", title="t", body="b"))
        r = TFIDFRetriever(s)
        self.assertEqual(r.retrieve("", k=3), [])


class TestRAGAgent(unittest.TestCase):
    def test_ask_returns_answer_with_sources(self):
        s = DocumentStore()
        seed_demo_docs(s)
        rag = RAGAgent(TFIDFRetriever(s), MockLLM())
        result = rag.ask("압력 인터락 대응 방법?")
        self.assertIn("answer", result)
        self.assertIn("sources", result)
        self.assertGreater(len(result["sources"]), 0)


if __name__ == "__main__":
    unittest.main()
