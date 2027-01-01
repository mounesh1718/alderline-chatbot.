"""Run live coordinator checks; Gemini calls may consume quota or incur charges."""

import json
import sqlite3
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
import refund_store
import tool_coordinator


def main_test():
    trace = []
    original_retrieve = main.retrieve_passages
    original_research = tool_coordinator.research
    original_lookup = refund_store.lookup
    history = []
    with tempfile.TemporaryDirectory() as temp:
        db_path = Path(temp) / "refunds.sqlite3"
        refund_store.seed(db_path)

        def retrieve(query):
            trace.append("search_policy")
            return original_retrieve(query)

        def lookup(identifier):
            trace.append("get_refund_status")
            return original_lookup(identifier, db_path)

        def research(*args, **kwargs):
            trace.append("research_public_information")
            result = original_research(*args, **kwargs)
            trace.append("web_status=" + result[0]["status"] + (f"/{result[0]['code']}" if 'code' in result[0] else ""))
            return result

        with patch.object(main, "retrieve_passages", side_effect=retrieve), patch.object(refund_store, "lookup", side_effect=lookup), patch.object(tool_coordinator, "research", side_effect=research):
            http = TestClient(main.app)

            def ask(label, question, use_history=False):
                trace.clear()
                response = http.post("/chat", json={"message": question, "history": history[-10:] if use_history else []})
                body = response.json()
                print(json.dumps({"case": label, "http": response.status_code, "tools": list(trace), **body}, ensure_ascii=False), flush=True)
                if use_history and response.status_code == 200:
                    history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": body["reply"]}])

            ask("greeting", "Hello")
            ask("photos", "How long do you keep my return photos?")
            ask("issued", "Has refund R102 been issued?")
            with sqlite3.connect(db_path) as db:
                db.execute("UPDATE refunds SET status = ?, issued_at = NULL WHERE return_id = ?", ("pending inspection", "R102"))
            db.close()
            ask("changed_demo_status", "What is the status of R102?")
            # Restore only the temporary demo database before testing the mixed question.
            with sqlite3.connect(db_path) as db:
                db.execute("UPDATE refunds SET status = ?, issued_at = ? WHERE return_id = ?", ("issued", "2026-11-29T12:30:00+05:30", "R102"))
            db.close()
            ask("missing_id", "What is my refund status?")
            ask("unknown_id", "Has refund R999 been issued?")
            ask("public_web", "What is Python used for?")
            ask("mixed", "Has R102 been issued, and how long should it take to arrive?")
            ask("unsupported", "Does Alderline offer refunds in cryptocurrency?")
            ask("return", "I got my order five days ago. Can I send it back if I changed my mind?", True)
            ask("followup", "What if it was on sale?", True)
            ask("damaged", "My Final Sale glasses arrived broken. Does reporting after 36 hours qualify for expedited review, and who pays for pickup?", True)
            ask("cash", "I paid cash on delivery. How do I get my refund?", True)
            ask("retention", "How long do you keep the photos I uploaded for my return?", True)
            ask("cryptocurrency", "Does Alderline offer refunds in cryptocurrency?", True)
            ask("python", "What is Python used for?", True)
            with patch.object(main, "retrieve_passages", side_effect=TimeoutError("simulated")):
                trace.clear()
                response = http.post("/chat", json={"message": "What is the return window?"})
                print(json.dumps({"case": "simulated_policy_timeout", "http": response.status_code, **response.json()}, ensure_ascii=False), flush=True)


def regression():
    questions = [
        "I got my order five days ago. Can I send it back if I changed my mind?",
        "What if it was on sale?",
        "My Final Sale glasses arrived broken. Does reporting after 36 hours qualify for expedited review, and who pays for pickup?",
        "I paid cash on delivery. How do I get my refund?",
        "How long do you keep the photos I uploaded for my return?",
        "Does Alderline offer refunds in cryptocurrency?",
        "What is Python used for?",
    ]
    history = []
    http = TestClient(main.app)
    for question in questions:
        response = http.post("/chat", json={"message": question, "history": history[-10:]})
        body = response.json()
        print(json.dumps({"question": question, "http": response.status_code, **body}, ensure_ascii=False), flush=True)
        if response.status_code == 200:
            history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": body["reply"]}])


if __name__ == "__main__":
    regression() if "--regression" in sys.argv else main_test()
