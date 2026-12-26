import unittest
from unittest.mock import patch
from rag import answer, DOCS
from evaluate import evaluate, UNKNOWN


class RetrievalTests(unittest.TestCase):
    def test_quote_is_verbatim(self):
        result = answer("Where is my bill?")
        self.assertEqual(result["source"], "receipt")
        self.assertEqual(result["answer"], DOCS["receipt"])

    def test_unknown(self):
        for q in UNKNOWN + [""]:
            self.assertIsNone(answer(q)["source"])

    def test_invalid_choice_and_timeout(self):
        for value in ["untrusted", [], TimeoutError()]:
            with patch("rag.select", side_effect=[value]):
                self.assertIsNone(answer("refunds", "mock")["source"])

    def test_regression(self):
        self.assertGreaterEqual(evaluate(True)["mrr@3"], .8)
