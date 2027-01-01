# Standalone document ingestion

This pipeline processes the Store Policy Handbook and Product Catalog PDFs independently. It does not change `main.py`, the frontend, the existing Gemini indexer, or the chatbot's retrieval. The new BGE vectors **cannot** be queried with the existing Gemini embedding model. A future retrieval change must use this same BGE model, immutable revision, normalization, 384 dimensions, and the active document generations.

## Run in Windows PowerShell

```powershell
cd D:\Demo_Chatbot\backend
.\.venv\Scripts\python.exe -m pip install -r requirements-ingestion.txt

# The local Tesseract and Elasticsearch downloads were installed for this run.
$env:TESSERACT_CMD = 'D:\Demo_Chatbot\backend\data\tools\tesseract\tesseract.exe'
$env:ELASTICSEARCH_URL = 'http://127.0.0.1:9201'
.\start-ingestion-elasticsearch.ps1

.\.venv\Scripts\python.exe -m ingestion.ingestion_pipeline data/raw/Alderline_Store_Policy_Handbook.pdf data/raw/Alderline_Product_Catalog_and_Care_Guide.pdf
.\.venv\Scripts\python.exe -m ingestion.verify_artifacts
.\.venv\Scripts\python.exe -m ingestion.verify_storage
```

Wait for Elasticsearch to respond at `http://127.0.0.1:9201` before ingestion. The local service is bound to loopback and has authentication disabled for development only. For an existing secured Elasticsearch 8.x service, set `ELASTICSEARCH_URL`, `ELASTICSEARCH_API_KEY`, and optionally `ELASTICSEARCH_CA_CERTS` instead of starting the local service. The official Python client is pinned to the 8.x server family. No separate Lucene or BM25 package is needed.

On a new machine, install Tesseract using the [Windows builds linked by Tesseract](https://github.com/UB-Mannheim/tesseract/wiki), including English and orientation data, and set `TESSERACT_CMD` to its executable. Elasticsearch 8.19.3 for Windows is available from [Elastic's artifact distribution](https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-8.19.3-windows-x86_64.zip); extract it under `backend/data/tools/` for the supplied startup script, or supply your own server. The first BGE run downloads model weights. Once cached, set `$env:HF_HUB_OFFLINE = '1'` for offline processing.

The settings in `.env.example` can be copied into the existing `.env` without changing its Gemini keys. `INGESTION_MODEL_REVISION` accepts an immutable Hugging Face commit. `main` resolves to a commit recorded in each database. Changing model revision requires a new Chroma collection; the script refuses to mix revisions or delete a working collection. Collection/index names can be configured using `Settings` for isolated migrations. Dependencies are kept in a separate requirements file because they include the substantial local PyTorch stack.

## Stages and local artifacts

Use `--stage extract` or `--stage chunk` to stop early; the default is `index`. `--data-dir <path>` isolates an entire run. Chunking consumes the structured extraction JSON, caches are hash/version keyed, and no extraction text is sent to Gemini.

- `data/raw/`: private source PDFs copied from Downloads.
- `data/extracted/`: UTF-8 structured page/block JSON, including tables, coordinates in PDF points, confidence, and retained layout blocks marked `excluded_as_layout`.
- `data/chunks/`: UTF-8 JSONL with one validated record per line.
- `data/chroma_db/`: persistent Chroma collection `alderline_documents`, cosine distance.
- Elasticsearch index `alderline_chunks`: original chunk text, explicit metadata mappings, built-in BM25.
- `data/embedding_cache.sqlite3`: normalized 384-dimensional vectors keyed by content and immutable model identity.
- `data/manifests/`: document failures, indexing state, warnings and metrics.
- `data/active_documents/`: the promoted generation and IDs, written only after both stores and smoke searches verify.
- `data/ingestion.log`: JSON log lines; `ingestion_report.json`, `artifact_audit.json`, and `storage_audit.json`: executed results.
- `data/samples/`: actual extraction/chunk examples and real Chroma/Elasticsearch records, including all 384 vector values in `storage_records.json`.

Private PDFs, generated JSON, caches, tools, logs and database data are ignored by Git. Model downloads use the standard user Hugging Face cache, outside Git. No new API key is needed for BGE.

## Integrity and recovery

The tokenizer and embedder use `BAAI/bge-small-en-v1.5` at the same resolved commit. Token counts include headings, product context, table headers, overlap and model special tokens. Final embedding input is checked against 500 tokens and the model's 512-token sequence capacity. LangChain's recursive splitter uses paragraph, sentence, line, word and finally character boundaries. Its overlap is a target up to 70 tokens within one oversized section, measured from actual shared source text. Tables are row-batched with repeated column headers; a pathological oversized row splits with its header retained. Short sections and unrelated sections have zero overlap. Unassigned source blocks or text spans cause an error.

Document IDs derive from source names. File hashes and extraction/chunk recipe fingerprints separate changed versions; deterministic IDs include these fingerprints. Both databases upsert the exact same IDs. A rerun verifies persisted text, metadata, dimensions and ID sets before skipping; missing/changed records trigger repair using the embedding cache. Elasticsearch transport and bulk helpers have bounded transient retries. Partial writes are not transactional across databases: failed manifests and lack of promotion identify incomplete generations. Rerunning repairs both stores. Old generations are retained, never deleted. Future retrieval must filter using the active generation manifest; counting an entire collection after updates can include historical generations.

A lock prevents simultaneous CLI ingestion into the same data directory. After a crash, remove `data/.ingestion.lock` only after confirming no ingestion process is running. Artifacts use atomic file replacement. Direct Python callers must use `exclusive_run` as well. There is no distributed multi-machine lock.

## OCR limitations and review

Native extraction is preferred; poor/empty text automatically triggers 300-DPI OCR. Native pages with image regions can use hybrid OCR. Preprocessing includes orientation correction, contrast, denoising, thresholding and conservative deskew; inverse transforms keep OCR boxes in the original PDF coordinate system.

Ruled OCR tables use detected cells. Borderless tables infer column boundaries from header gaps and row alignment; those tables always carry review warnings. Low-confidence words, numerical values and SKU-like strings are retained and reported. `indexed_needs_review` means both database writes were verified but source fidelity still requires review; it does **not** certify OCR accuracy. Read `ingestion_report.json` for the page-specific words. For example, the handbook scan contains a low-confidence `WAR-O09` reading that needs comparison with the PDF. No correction is guessed.

Reading order, heading hierarchy and repeated margins use layout heuristics, so arbitrary multi-column layouts, merged/irregular scanned tables, diagrams and charts require visual validation. Visual labels are OCR text; the pipeline does not infer graphical meaning. Ambiguous hyphenation is preserved instead of guessing a compound word. Native tables are extracted once with pdfplumber and excluded from native line extraction by coordinates. The audit checks preservation of numerical tokens on native pages; OCR fidelity cannot be certified by text-only comparisons.

## Tests

```powershell
cd D:\Demo_Chatbot\backend
$env:TESSERACT_CMD = 'D:\Demo_Chatbot\backend\data\tools\tesseract\tesseract.exe'
$env:HF_HUB_OFFLINE = '1'
$env:ELASTICSEARCH_URL = 'http://127.0.0.1:9201'
$env:RUN_INGESTION_INTEGRATION = '1'
.\.venv\Scripts\python.exe -m pytest tests -q --basetemp=data/test_run_new

# Existing chatbot regression tests
.\.venv\Scripts\python.exe -m pytest test_main.py -q --basetemp=data/chat_test_run_new
```

Use a fresh temporary directory for each run under restrictive Windows permissions. Without the integration flag, the live BGE/Elasticsearch test is explicitly skipped. It uses its own temporary Chroma directory and a dedicated test Elasticsearch index, verifies real normalized vectors and persistent readback, injects an interruption after Chroma writes, then verifies recovery and idempotency. The isolated test index is retained for inspection. OCR tests skip explicitly when the executable is unavailable.

Model reference: [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5). Client reference: [Elasticsearch bulk helpers](https://www.elastic.co/docs/reference/elasticsearch/clients/python/client-helpers).

## Executed verification — 11 December 2026

Both supplied PDFs were copied from Downloads to `data/raw/` and processed through actual Tesseract, BGE, Chroma and Elasticsearch. The final implementation produced:

| Document | Pages | OCR pages | Tables | Current chunks | Token min / max / mean |
|---|---:|---:|---:|---:|---|
| Store Policy Handbook | 10 | 2 (pages 2, 6) | 10 | 108 | 39 / 224 / 79.58 |
| Product Catalog and Care Guide | 10 | 2 (pages 6, 7) | 10 | 88 | 56 / 345 / 100.51 |
| Total | 20 | 4 | 20 | 196 | 39 / 345 / 88.98 |

Both databases contain the same **196 current-generation records**, each with a normalized 384-dimensional BGE embedding in Chroma. The final corrected run generated 55 new document vectors and reused 141 cached vectors; its immediate rerun generated zero and changed neither database's count. There are **608 total records per database**, comprising the current 196 plus 412 retained historical records from validation iterations. These are distinct versioned IDs. No working generation was deleted. The active manifests identify which 196 records future retrieval should use.

All **22 ingestion tests passed**, including real model embeddings, native horizontal-rule column reconstruction, scanned/hybrid OCR, oversized-section overlap, short-section/table preservation, row splitting, dimensions, persistence, failure tracking, interrupted-write recovery and idempotency. All **22 existing chatbot backend regression tests passed**. Compilation and `pip check` passed. Dependency deprecation warnings remain; no failing tests were suppressed. Exact installed versions are in `data/dependency_versions.json`.

The artifact audit found no missing word or numerical-token occurrences on the 16 native pages; all chunks have unique IDs, valid token counts and known source blocks. A semantic storage smoke query about the return deadline retrieved the return eligibility section; a product question and keyword search found FUR-ST32 records. These checks exercise storage only, not the chatbot UI.

**Remaining review:** both documents are marked `indexed_needs_review`. The four OCR pages have inferred table layouts and low-confidence words. In particular, the handbook's `WAR-O09` reading differs from the visually observed `WAR-09` heading. The source OCR output is retained and flagged rather than silently corrected. Catalog dimensions also have low-confidence spacing/recognition warnings. Full OCR accuracy and arbitrary layout fidelity are not certified. Review these before using the new corpus for production answers.

Created modules: `ingestion/{extract_pdf,ocr_processor,text_cleaner,chunk_documents,embedding_service,chroma_store,elasticsearch_store,ingestion_pipeline,schemas,verify_artifacts,verify_storage}.py`, its package initializer, `config/ingestion_config.py` and initializer, `tests/{conftest,test_extraction,test_chunking,test_embeddings,test_storage,test_pipeline,test_live_storage}.py`, `requirements-ingestion.txt`, `start-ingestion-elasticsearch.ps1` and this guide. Updated `.env.example` with ingestion-only settings and the root `.gitignore` with private/generated-data exclusions. Existing user changes elsewhere in the working tree were preserved.

Actual examples: `data/samples/alderline-store-policy-handbook.json` and `data/samples/alderline-product-catalog-and-care-guide.json` contain extracted-page and chunk objects; `data/samples/storage_records.json` contains real Chroma and Elasticsearch records with complete 384-value vectors. Reports: `data/ingestion_report.json`, `data/artifact_audit.json`, `data/storage_audit.json`, and `data/final_first_run_report.json`.
