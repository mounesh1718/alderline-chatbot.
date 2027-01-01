import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from google.genai import errors, types

import main
import refund_store
import tool_coordinator as tc


def tool_call(name, args):
    content = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=None)


def answer(text):
    content = types.Content(role="model", parts=[types.Part.from_text(text=text)])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=text)


PASSAGE = {"id": "S1", "chunk_id": "p1", "text": "Eligible items can be returned in 14 calendar days.",
           "source_file": "policy.pdf", "section": "Standard return window", "page_start": 1, "page_end": 1}


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.http = TestClient(main.app)
        self.gemini = MagicMock()
        patcher = patch.object(main, "client", self.gemini)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_blank_is_rejected(self):
        self.assertEqual(self.http.post("/chat", json={"message": " "}).status_code, 422)
        self.gemini.models.generate_content.assert_not_called()

    def test_greeting_has_no_tool_call(self):
        self.gemini.models.generate_content.return_value = answer("Hello! How can I help?")
        with patch.object(main, "retrieve_passages") as retrieve:
            result = self.http.post("/chat", json={"message": "Hello"}).json()
        self.assertEqual(result, {"reply": "Hello! How can I help?", "sources": []})
        retrieve.assert_not_called()
        self.assertEqual(self.gemini.models.generate_content.call_count, 1)

    def test_policy_source_and_tool_exchange(self):
        self.gemini.models.generate_content.side_effect = [tool_call("search_policy", {"query": "return window"}), answer("If eligible, 14 days. [S1]")]
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]) as retrieve:
            response = self.http.post("/chat", json={"message": "Return window?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sources"][0]["page_start"], 1)
        retrieve.assert_called_once_with("return window")
        contents = self.gemini.models.generate_content.call_args.kwargs["contents"]
        self.assertEqual(contents[-1].parts[0].function_response.name, "search_policy")

    def test_unknown_citation_fails_closed(self):
        self.gemini.models.generate_content.return_value = answer("It takes 14 days [S99].")
        self.assertEqual(self.http.post("/chat", json={"message": "return"}).status_code, 503)

    def test_tool_errors_are_reported(self):
        self.gemini.models.generate_content.side_effect = [tool_call("search_policy", {"query": "policy"}), answer("I couldn't check the policy. Please try again.")]
        with patch.object(main, "retrieve_passages", side_effect=TimeoutError()):
            result = self.http.post("/chat", json={"message": "policy"}).json()
        self.assertIn("couldn't", result["reply"])
        self.assertEqual(result["sources"], [])

    def test_refund_lookup_and_rerun_safe_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "refunds.sqlite3"
            refund_store.seed(path)
            with sqlite3.connect(path) as db:
                db.execute("UPDATE refunds SET status = ? WHERE return_id = ?", ("updated", "R102"))
            db.close()
            refund_store.seed(path)
            self.assertEqual(refund_store.lookup("R102", path)["record"]["status"], "updated")
            self.assertEqual(refund_store.lookup("R999", path)["status"], "not_found")
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM refunds").fetchone()[0], 3)
            db.close()
            original = refund_store.lookup
            with patch.object(refund_store, "lookup", side_effect=lambda identifier: original(identifier, path)):
                self.gemini.models.generate_content.side_effect = [tool_call("get_refund_status", {"return_id": "R102"}), answer("R102 is updated.")]
                result = self.http.post("/chat", json={"message": "R102?"}).json()
            self.assertIn("demo", result["reply"].lower())
            self.assertEqual(result["sources"], [])

    def test_public_query_privacy(self):
        self.assertTrue(tc.valid_public_query("What is Python used for?"))
        self.assertFalse(tc.valid_public_query("Find refund R102"))
        self.assertFalse(tc.valid_public_query("Find me at alice@example.com"))

    def test_research_attaches_grounded_source(self):
        chunk = SimpleNamespace(web=SimpleNamespace(uri="https://python.org/", title="Python"))
        support = SimpleNamespace(segment=SimpleNamespace(text="Python is a programming language."), grounding_chunk_indices=[0])
        metadata = SimpleNamespace(grounding_chunks=[chunk], grounding_supports=[support])
        helper = SimpleNamespace(candidates=[SimpleNamespace(grounding_metadata=metadata)])
        self.gemini.models.generate_content.side_effect = [tool_call("research_public_information", {"query": "What is Python used for?"}), helper, answer("Python is a programming language. [W1]")]
        result = self.http.post("/chat", json={"message": "What is Python used for?"}).json()
        self.assertEqual(result["sources"][0]["url"], "https://python.org/")
        self.assertEqual(result["sources"][0]["kind"], "web")
        helper_call = self.gemini.models.generate_content.call_args_list[1].kwargs
        self.assertEqual(helper_call["contents"], "What is Python used for?")
        self.assertEqual(helper_call["model"], main.SEARCH_MODEL)

    def test_privacy_guard_does_not_call_helper(self):
        result, sources = tc.research(self.gemini, "helper", "Find refund R102 for alice@example.com")
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(sources, [])
        self.gemini.models.generate_content.assert_not_called()

    def test_multiple_tools_are_returned_to_coordinator(self):
        self.gemini.models.generate_content.side_effect = [
            tool_call("get_refund_status", {"return_id": "R102"}),
            tool_call("search_policy", {"query": "UPI refund timeline"}),
            answer("Demo data: R102 was issued. Refunds take 14 days. [S1]"),
        ]
        found = {"status": "found", "demo": True, "record": {"return_id": "R102", "status": "issued", "payment_method": "UPI"}}
        with patch.object(refund_store, "lookup", return_value=found) as lookup, patch.object(main, "retrieve_passages", return_value=[PASSAGE]) as retrieve:
            result = self.http.post("/chat", json={"message": "Has R102 been issued and how long?"}).json()
        lookup.assert_called_once_with("R102")
        retrieve.assert_called_once_with("UPI refund timeline")
        self.assertIn("demo", result["reply"].lower())
        self.assertEqual(result["sources"][0]["page_start"], 1)

    def test_no_grounding_is_not_reported_as_success(self):
        helper = SimpleNamespace(candidates=[SimpleNamespace(grounding_metadata=None)])
        self.gemini.models.generate_content.return_value = helper
        result, sources = tc.research(self.gemini, "helper", "What is Python?")
        self.assertEqual(result["status"], "ungrounded")
        self.assertEqual(sources, [])

    def test_failed_search_cannot_return_unsourced_claim(self):
        self.gemini.models.generate_content.side_effect = [
            tool_call("research_public_information", {"query": "What is Python used for?"}),
            answer("Python is used for many things."),
        ]
        with patch.object(tc, "research", return_value=({"status": "error", "message": "unavailable"}, [])):
            result = self.http.post("/chat", json={"message": "What is Python used for?"}).json()
        self.assertEqual(result["reply"], "I couldn't complete that lookup right now. Please try again.")
        self.assertEqual(result["sources"], [])

    def test_unknown_tool_is_not_executed(self):
        self.gemini.models.generate_content.side_effect = [tool_call("delete_refunds", {"query": "all"}), answer("I couldn't complete that lookup.")]
        with patch.object(refund_store, "lookup") as lookup:
            result = self.http.post("/chat", json={"message": "test"}).json()
        lookup.assert_not_called()
        self.assertIn("couldn't", result["reply"])

    def test_search_quota_error_is_logged_without_private_content(self):
        self.gemini.models.generate_content.side_effect = errors.ClientError(
            429, {"error": {"message": "secret-key private-query", "status": "RESOURCE_EXHAUSTED"}}
        )
        with self.assertLogs("alderline", level="INFO") as logs:
            result, sources = tc.research(self.gemini, "test-model", "What is Python used for?")
        self.assertEqual(result["code"], 429)
        self.assertEqual(sources, [])
        self.assertIn("HTTP 429", " ".join(logs.output))
        self.assertNotIn("secret-key", " ".join(logs.output))
        self.assertNotIn("Python", " ".join(logs.output))

    def test_search_auth_error_is_distinguished(self):
        self.gemini.models.generate_content.side_effect = errors.ClientError(
            403, {"error": {"message": "private value", "status": "PERMISSION_DENIED"}}
        )
        with self.assertLogs("alderline", level="INFO") as logs:
            result, _ = tc.research(self.gemini, "helper", "What is Python?")
        self.assertEqual(result["code"], 403)
        self.assertIn("HTTP 403", " ".join(logs.output))
        self.assertNotIn("private value", " ".join(logs.output))

    def test_search_timeout_is_logged_and_returns_error(self):
        self.gemini.models.generate_content.side_effect = TimeoutError("do not log this query")
        with self.assertLogs("alderline", level="INFO") as logs:
            result, sources = tc.research(self.gemini, "helper", "What is Python?")
        self.assertEqual(result["status"], "error")
        self.assertEqual(sources, [])
        self.assertIn("TimeoutError", " ".join(logs.output))
        self.assertNotIn("do not log this query", " ".join(logs.output))

    def test_endpoint_logs_tool_path_without_question_or_refund_id(self):
        self.gemini.models.generate_content.side_effect = [
            tool_call("get_refund_status", {"return_id": "R102"}), answer("Demo data: issued.")
        ]
        found = {"status": "found", "demo": True, "record": {"return_id": "R102", "status": "issued"}}
        with patch.object(refund_store, "lookup", return_value=found), self.assertLogs("alderline", level="INFO") as logs:
            response = self.http.post("/chat", json={"message": "Secret question R102"})
        self.assertEqual(response.status_code, 200)
        output = " ".join(logs.output)
        self.assertIn("Tool started: get_refund_status", output)
        self.assertIn("status: found", output)
        self.assertIn("Response ready", output)
        self.assertNotIn("Secret question", output)
        self.assertNotIn("R102", output)

    def test_missing_key_logs_clear_cause(self):
        with patch.object(main, "client", None), self.assertLogs("alderline", level="INFO") as logs:
            response = self.http.post("/chat", json={"message": "Hello"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("API key is not configured", " ".join(logs.output))

    def test_coordinator_quota_error_is_logged_safely(self):
        self.gemini.models.generate_content.side_effect = errors.ClientError(
            429, {"error": {"message": "secret", "status": "RESOURCE_EXHAUSTED"}}
        )
        with self.assertLogs("alderline", level="INFO") as logs:
            response = self.http.post("/chat", json={"message": "Hello"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("HTTP 429", " ".join(logs.output))
        self.assertNotIn("secret", " ".join(logs.output))

    def test_ungrounded_search_is_logged(self):
        self.gemini.models.generate_content.return_value = SimpleNamespace(candidates=[SimpleNamespace(grounding_metadata=None)])
        with self.assertLogs("alderline", level="INFO") as logs:
            result, _ = tc.research(self.gemini, "helper", "What is Python?")
        self.assertEqual(result["status"], "ungrounded")
        self.assertIn("no grounding metadata", " ".join(logs.output))

    def test_invalid_tool_arguments_are_not_executed(self):
        self.gemini.models.generate_content.side_effect = [
            tool_call("get_refund_status", {"return_id": ["R102"]}), answer("Please try again.")
        ]
        with patch.object(refund_store, "lookup") as lookup:
            response = self.http.post("/chat", json={"message": "refund"})
        lookup.assert_not_called()
        self.assertEqual(response.status_code, 200)

    def test_tool_call_limit_returns_retry(self):
        self.gemini.models.generate_content.side_effect = [
            tool_call("search_policy", {"query": "return policy"}) for _ in range(tc.MAX_CALLS + 1)
        ]
        with patch.object(main, "retrieve_passages", return_value=[PASSAGE]):
            response = self.http.post("/chat", json={"message": "return policy"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], main.RETRY)


if __name__ == "__main__":
    unittest.main()
