import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import main


PASSAGE = {"id": "S1", "chunk_id": "policy-p1-c01", "text": "Returns are accepted within 14 days.",
           "source_file": "policy.pdf", "section": "Standard return window", "page_start": 1, "page_end": 1}


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.http = TestClient(main.app)
        self.gemini = MagicMock()
        patcher = patch.object(main, "client", self.gemini)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_grounded_answer_and_source(self):
        self.gemini.models.generate_content.return_value = SimpleNamespace(text="Eligible items have 14 days. [S1]")
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]):
            response = self.http.post("/chat", json={"message": "When can I return it?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sources"][0]["section"], "Standard return window")
        self.assertEqual(response.json()["sources"][0]["page_start"], 1)
        args = self.gemini.models.generate_content.call_args.kwargs
        self.assertEqual(args["config"].system_instruction, main.SYSTEM_PROMPT)
        self.assertEqual(json.loads(args["contents"])["question"], "When can I return it?")

    def test_empty_retrieval_returns_fallback(self):
        with patch.object(main, "retrieve_passages", return_value=[]):
            response = self.http.post("/chat", json={"message": "What is the return policy?"})
        self.assertEqual(response.json(), {"reply": main.FALLBACK, "sources": []})
        self.gemini.models.generate_content.assert_not_called()

    def test_followup_uses_recent_history_for_retrieval_and_context(self):
        self.gemini.models.generate_content.return_value = SimpleNamespace(text="Sale items follow the standard window. [S1]")
        history = [{"role": "user", "content": "What is the return window?"}, {"role": "assistant", "content": "14 days. [S1]"}]
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]) as retrieve:
            response = self.http.post("/chat", json={"message": "What about sale items?", "history": history})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(retrieve.call_args.args[0], "What is the return window?\nWhat about sale items?")
        self.assertEqual(json.loads(self.gemini.models.generate_content.call_args.kwargs["contents"])["conversation_history"], history)

    def test_new_question_does_not_pollute_retrieval_with_previous_topic(self):
        self.gemini.models.generate_content.return_value = SimpleNamespace(text="Choose UPI or bank transfer. [S1]")
        history = [{"role": "user", "content": "My Final Sale glasses arrived broken."}]
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]) as retrieve:
            response = self.http.post("/chat", json={"message": "I paid cash on delivery. How do I get my refund?", "history": history})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(retrieve.call_args.args[0], "I paid cash on delivery. How do I get my refund?")

    def test_clarifying_question_has_no_sources(self):
        self.gemini.models.generate_content.return_value = SimpleNamespace(text="Was the item purchased online or in a store?")
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]):
            response = self.http.post("/chat", json={"message": "How can I return it?"})
        self.assertEqual(response.json(), {"reply": "Was the item purchased online or in a store?", "sources": []})

    def test_unsupported_question_has_no_sources(self):
        self.gemini.models.generate_content.return_value = SimpleNamespace(text=main.FALLBACK)
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]):
            response = self.http.post("/chat", json={"message": "Cryptocurrency?"})
        self.assertEqual(response.json(), {"reply": main.FALLBACK, "sources": []})

    def test_greeting_and_thanks_do_not_require_retrieval(self):
        with patch.object(main, "retrieve_passages") as retrieve:
            self.assertEqual(self.http.post("/chat", json={"message": "Hello!"}).json(), {"reply": main.GREETING, "sources": []})
            self.assertEqual(self.http.post("/chat", json={"message": "Thank you!"}).json(), {"reply": main.THANKS, "sources": []})
            retrieve.assert_not_called()

    def test_outside_question_has_no_sources(self):
        self.gemini.models.generate_content.return_value = SimpleNamespace(text=main.OUTSIDE)
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]):
            response = self.http.post("/chat", json={"message": "What is the capital of France?"})
        self.assertEqual(response.json(), {"reply": main.OUTSIDE, "sources": []})

    def test_unknown_citation_fails_closed(self):
        self.gemini.models.generate_content.return_value = SimpleNamespace(text="Answer [S9]")
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]):
            response = self.http.post("/chat", json={"message": "What is the return policy?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], main.RETRY)

    def test_grouped_citations_are_validated_and_displayed(self):
        second = {**PASSAGE, "id": "S2", "chunk_id": "policy-p2-c01", "section": "Damage", "page_start": 2, "page_end": 2}
        self.gemini.models.generate_content.return_value = SimpleNamespace(text="Answer [S1, S2].")
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE, second]):
            response = self.http.post("/chat", json={"message": "What is the return policy?"})
        self.assertEqual(response.json()["reply"], "Answer [S1] [S2].")
        self.assertEqual([source["id"] for source in response.json()["sources"]], ["S1", "S2"])

    def test_unknown_grouped_citation_fails_closed(self):
        self.gemini.models.generate_content.return_value = SimpleNamespace(text="Answer [S1, S99].")
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]):
            response = self.http.post("/chat", json={"message": "What is the return policy?"})
        self.assertEqual(response.status_code, 503)

    def test_retrieval_failure_returns_retry(self):
        with patch.object(main, "retrieve_passages", side_effect=RuntimeError("offline")):
            response = self.http.post("/chat", json={"message": "What is the return policy?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], main.RETRY)

    def test_generation_failure_returns_retry(self):
        self.gemini.models.generate_content.side_effect = RuntimeError("offline")
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]):
            response = self.http.post("/chat", json={"message": "What is the return policy?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], main.RETRY)

    def test_blank_message_is_rejected(self):
        response = self.http.post("/chat", json={"message": "   "})
        self.assertEqual(response.status_code, 422)
        self.gemini.models.embed_content.assert_not_called()

    def test_question_embedding_queries_three_passages(self):
        self.gemini.models.embed_content.return_value = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])
        collection = MagicMock()
        collection.count.return_value = 1
        collection.query.return_value = {"ids": [["policy-p1-c01"]], "documents": [[PASSAGE["text"]]],
                                         "metadatas": [[{k: PASSAGE[k] for k in ("source_file", "section", "page_start", "page_end")}]]}
        with patch.object(main, "get_collection", return_value=collection):
            passages = main.retrieve_passages("Question?")
        self.assertEqual(passages, [PASSAGE])
        self.assertEqual(collection.query.call_args.kwargs["n_results"], 3)
        self.assertEqual(self.gemini.models.embed_content.call_args.kwargs["model"], main.EMBEDDING_MODEL)


if __name__ == "__main__":
    unittest.main()
