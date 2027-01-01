"""Embed the Alderline chunks with Gemini and persist them in Chroma."""

import json
import math
import os
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

BACKEND = Path(__file__).resolve().parent
load_dotenv(BACKEND / ".env")
INPUT = BACKEND / "chunks.json"
STORAGE = BACKEND / "chroma_data"
COLLECTION = "alderline-return-policy"
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
REQUIRED = ("document_id", "source_file", "section", "page_start", "page_end")


def load_chunks(path=INPUT):
    with path.open(encoding="utf-8") as source:
        records = json.load(source)
    if not isinstance(records, list) or not records:
        raise ValueError("chunks.json must contain a nonempty JSON array.")
    problems = []
    seen = set()
    for index, record in enumerate(records, 1):
        label = f"Record {index}"
        if not isinstance(record, dict):
            problems.append(f"{label}: expected an object.")
            continue
        identifier = record.get("chunk_id")
        if not isinstance(identifier, str) or not identifier.strip():
            problems.append(f"{label}: chunk_id must be a nonempty string.")
        elif identifier in seen:
            problems.append(f"{label}: duplicate chunk_id {identifier!r}.")
        else:
            seen.add(identifier)
        if not isinstance(record.get("text"), str) or not record["text"].strip():
            problems.append(f"{label}: text must be a nonempty string.")
        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            problems.append(f"{label}: metadata must be an object.")
            continue
        for name in REQUIRED[:3]:
            if not isinstance(metadata.get(name), str) or not metadata[name].strip():
                problems.append(f"{label}: metadata.{name} must be a nonempty string.")
        for name in REQUIRED[3:]:
            if type(metadata.get(name)) is not int or metadata[name] < 1:
                problems.append(f"{label}: metadata.{name} must be a positive integer.")
        if all(type(metadata.get(name)) is int for name in REQUIRED[3:]) and metadata["page_start"] > metadata["page_end"]:
            problems.append(f"{label}: page_start cannot exceed page_end.")
        for key, value in metadata.items():
            if not isinstance(key, str) or type(value) not in (str, int, float, bool) or (type(value) is float and not math.isfinite(value)):
                problems.append(f"{label}: metadata {key!r} must be a Chroma-compatible scalar.")
    if problems:
        raise ValueError("Invalid input:\n" + "\n".join(problems))
    return records


def embed_one(client, record):
    response = client.models.embed_content(model=EMBEDDING_MODEL, contents=record["text"])
    if not response.embeddings or len(response.embeddings) != 1:
        raise ValueError(f"Expected one embedding for {record['chunk_id']}.")
    vector = response.embeddings[0].values
    if not vector or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector) or not any(vector):
        raise ValueError(f"Invalid or empty embedding for {record['chunk_id']}.")
    return vector


def upsert(collection, records, vectors):
    collection.upsert(ids=[r["chunk_id"] for r in records],
                      documents=[r["text"] for r in records],
                      metadatas=[r["metadata"] for r in records],
                      embeddings=vectors)


def verify_record(collection, record, dimensions):
    result = collection.get(ids=[record["chunk_id"]], include=["documents", "metadatas", "embeddings"])
    if (result["ids"] != [record["chunk_id"]] or result["documents"][0] != record["text"]
            or result["metadatas"][0] != record["metadata"]
            or len(result["embeddings"][0]) != dimensions):
        raise ValueError(f"Read-back verification failed for {record['chunk_id']}.")


def main():
    try:
        records = load_chunks()
        load_dotenv(BACKEND / ".env")
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY in backend/.env before indexing.")
        client = genai.Client(api_key=key, http_options=types.HttpOptions(
            timeout=60000, retry_options=types.HttpRetryOptions(attempts=1)))
        database = chromadb.PersistentClient(path=str(STORAGE))
        collection = database.get_or_create_collection(
            name=COLLECTION, embedding_function=None,
            metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL},
        )
        settings = collection.metadata or {}
        if (settings.get("hnsw:space") != "cosine"
                or (collection.configuration.get("hnsw") or {}).get("space") != "cosine"
                or settings.get("embedding_model") != EMBEDDING_MODEL):
            raise ValueError("Existing collection has incompatible distance or embedding model settings; use a separate collection.")
        existing = set(collection.get(include=[])['ids'])
        expected = {record["chunk_id"] for record in records}
        if existing - expected:
            raise ValueError("Existing collection contains IDs absent from chunks.json; no records were deleted or updated.")

        first = embed_one(client, records[0])
        dimensions = len(first)
        upsert(collection, records[:1], [first])
        verify_record(collection, records[0], dimensions)
        print(f"First chunk stored and verified ({dimensions} dimensions).", flush=True)

        vectors = [first]
        for index, record in enumerate(records[1:], start=2):
            vector = embed_one(client, record)
            if len(vector) != dimensions:
                raise ValueError(f"Inconsistent embedding dimensions for {record['chunk_id']}.")
            vectors.append(vector)
            print(f"Embedded {index}/{len(records)} chunks.", flush=True)
        upsert(collection, records, vectors)
        # Repeat the upsert to verify that reruns do not create duplicate IDs.
        upsert(collection, records, vectors)
        reopened = chromadb.PersistentClient(path=str(STORAGE)).get_collection(COLLECTION, embedding_function=None)
        actual = reopened.get(include=[])['ids']
        if len(actual) != len(records) or set(actual) != expected or reopened.count() != len(records):
            raise ValueError("Collection count or IDs do not match chunks.json.")
        verify_record(reopened, records[0], dimensions)
        print(f"Collection: {COLLECTION}\nStorage: {STORAGE}\nModel: {EMBEDDING_MODEL}\nDimensions: {dimensions}\nRecords: {reopened.count()}\nRepeated upsert: no duplicates")
        return 0
    except errors.APIError as error:
        print(f"Gemini API error ({error.code}): {error.message}", file=sys.stderr)
    except Exception as error:
        print(f"Indexing failed: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
