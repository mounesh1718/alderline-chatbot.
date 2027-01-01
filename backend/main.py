"""
FastAPI backend: modern POST /api/chat and compatibility POST /chat.

Compatibility request flow
--------------------------
The current React app uses the typed hybrid workflow in rag/ via /api/chat.
The following flow remains available to compatibility clients:
1. A client sends {"message": "...", "history": [...]} to /chat.
   (In development the Vite dev server forwards /chat to this server.)
2. FastAPI checks the body against the ChatRequest model below.
   A blank message is rejected here with HTTP 422, before any model call.
3. Gemini requests tools; the server validates and executes each request.
4. Gemini writes a reply using the resulting policy, refund, or web data.
5. We validate citations and return the reply and cited source metadata.
   If the call fails or times out, we return an HTTP error with a
   plain-English "detail" message that the React app shows to the user.
"""

import math
import os
import time
import uuid
from pathlib import Path
from typing import Literal

import chromadb
import tool_coordinator
from diagnostics import error_info, event, request_id
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator

from index_chunks import COLLECTION as COLLECTION_NAME, EMBEDDING_MODEL, STORAGE

# Read settings from backend/.env into environment variables.
load_dotenv(Path(__file__).resolve().parent / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
SEARCH_MODEL = os.getenv("GEMINI_SEARCH_MODEL", "gemini-3.5-flash-lite")
ENABLE_LEGACY_CHAT = os.getenv("ENABLE_LEGACY_CHAT", "true").lower() == "true"

RETRY = "I couldn't complete that request right now. Please try again."
TIMEOUT_SECONDS = 20  # bound each Gemini request

# The SDK client. We only build it if a key is configured, so the server can
# still start and give a helpful error instead of crashing.
client = (
    genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(
            timeout=TIMEOUT_SECONDS * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    if API_KEY
    else None
)

app = FastAPI(title="Demo Chatbot")

# The modern online workflow uses the separately ingested BGE corpus.
# Keep /chat below as a compatibility endpoint for the existing tool demo.
from rag.api import install as install_rag
install_rag(app)


# ---------- Request / response shapes (Pydantic) ----------


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10_000)


class ChatRequest(BaseModel):
    message: str = Field(max_length=4_000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=50)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be blank.")
        return value.strip()


class ChatResponse(BaseModel):
    reply: str
    sources: list["Source"] = Field(default_factory=list)


class Source(BaseModel):
    id: str
    kind: Literal["policy", "web"] = "policy"
    chunk_id: str | None = None
    source_file: str | None = None
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    title: str | None = None
    url: str | None = None


def get_collection():
    # Never create or rebuild the index as part of a chat request.
    if not (STORAGE / "chroma.sqlite3").is_file():
        raise RuntimeError("Policy index is missing.")
    collection = chromadb.PersistentClient(path=str(STORAGE)).get_collection(
        COLLECTION_NAME, embedding_function=None
    )
    if ((collection.metadata or {}).get("embedding_model") != EMBEDDING_MODEL
            or (collection.configuration.get("hnsw") or {}).get("space") != "cosine"):
        raise RuntimeError("Policy index configuration is incompatible.")
    return collection


def retrieve_passages(question: str) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    embedding = client.models.embed_content(model=EMBEDDING_MODEL, contents=question)
    if not embedding.embeddings or len(embedding.embeddings) != 1:
        raise ValueError("Question embedding is missing.")
    vector = embedding.embeddings[0].values
    if not vector or any(not math.isfinite(value) for value in vector):
        raise ValueError("Question embedding is invalid.")
    result = collection.query(query_embeddings=[vector], n_results=3,
                              include=["documents", "metadatas"])
    ids = result["ids"][0]
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    if len(ids) != len(documents) or len(ids) != len(metadatas):
        raise ValueError("Incomplete policy search results.")
    passages = []
    for chunk_id, text, metadata in zip(ids, documents, metadatas):
        if (not isinstance(text, str) or not text.strip() or not isinstance(metadata, dict)
                or not isinstance(metadata.get("source_file"), str)
                or not isinstance(metadata.get("section"), str)
                or type(metadata.get("page_start")) is not int
                or type(metadata.get("page_end")) is not int):
            raise ValueError("Invalid policy passage or source metadata.")
        passages.append({"id": f"S{len(passages) + 1}", "chunk_id": chunk_id,
                         "text": text, "source_file": metadata["source_file"],
                         "section": metadata["section"], "page_start": metadata["page_start"],
                         "page_end": metadata["page_end"]})
    return passages


# ---------- The endpoint ----------


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if not ENABLE_LEGACY_CHAT:
        raise HTTPException(status_code=410, detail="Please use the current chat endpoint.")
    token = request_id.set(uuid.uuid4().hex[:8])
    started = time.monotonic()
    try:
        event("Chat request started (history messages: %d)", len(request.history))
        if client is None:
            event("Gemini API key is not configured", level=30)
            raise HTTPException(status_code=503, detail=RETRY)
        reply, sources = tool_coordinator.run(client, MODEL, SEARCH_MODEL, request.message, request.history, retrieve_passages)
        event("Response ready (sources: %d, elapsed: %.2fs)", len(sources), time.monotonic() - started)
        return ChatResponse(reply=reply, sources=[Source(**source) for source in sources])
    except HTTPException:
        raise
    except Exception as error:
        event("Chat failed: %s (elapsed: %.2fs)", error_info(error), time.monotonic() - started, level=40)
        raise HTTPException(status_code=503, detail=RETRY)
    finally:
        request_id.reset(token)
