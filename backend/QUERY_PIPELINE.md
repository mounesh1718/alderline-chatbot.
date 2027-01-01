# Online Alderline RAG workflow

## Multi-part questions and partial answers

Questions containing two to four explicit question-mark-delimited parts use bounded, separate hybrid searches and reranking per part; the original message is preserved for generation. A leading pronoun in a later part retains the customer's preceding wording. Per-part candidates are merged with rank fusion and the first selected passage for each available part is protected during token-budget trimming. If a part returns no candidates, one bounded retry can include an existing SKU from the question. Candidate presence does not prove semantic coverage, and questions without explicit question marks or with more than four parts still use the original single-query path.

After one corrective regeneration, an independently verified claim can be returned as a partial answer with an identified unresolved question when its part can be mapped safely. Deterministic checks cover source IDs, quotes, numbers and selected conditions; the semantic verification is a model judgment rather than proof. A policy's missing detail is not treated as proof of a prohibition. Gemini 3.5 Flash Lite requests use minimal thinking and retain the 500-token structured-output limit; other configured models keep their existing thinking settings.

## Terminal request summaries

The default terminal output is one readable block per completed chat request. It includes the result, elapsed time, retry count, Redis retrieval-cache hit/miss/write/unavailable status, per-worker rerank-cache status, candidate counts, question token count, estimated assembled-input tokens, per-Gemini-call provider token counts, and validation/error status. Counts unavailable because no Gemini generation completed are labeled unavailable, not zero. The estimate is not provider billing usage. Retrieval cache holds reusable public search candidates, not chat answers; the rerank cache is a separate in-process cache. Greetings and bypassed or sensitive requests may not use Redis retrieval cache.

Set `RAG_LOG_STAGES=true` in `.env` for individual stage events and `RAG_LOG_FORMAT=json` for structured request summaries. Logs intentionally omit API keys, raw prompts and PDF passages. Start the backend in the terminal where the output is wanted, and restart it after changing `.env`.

## Health and extraction review update

`GET /api/health` probes Redis and Elasticsearch at request time and reports whether the local models are loaded. Gemini is reported as `configured_unverified` when a key is present: health does not make a billable provider request and cannot establish that the key or quota is valid. Redis connection and socket timeouts default to three seconds and can be configured with `REDIS_TIMEOUT_SECONDS`.

Each ingestion, including UI uploads, compares native PDF words and numeric tokens with extracted blocks on each native-text page. Missing content is flagged in the extraction quality report; scanned or hybrid pages are always flagged for manual visual review. This is a detection aid, not a guarantee of OCR accuracy or reading order. The two current documents passed native comparisons on 16 pages; handbook pages 2 and 6 and catalog pages 6 and 7 require OCR review.

Long-query handling currently removes only repeated, identical sentences in the search query while retaining the original question for generation. It is not general query rewriting or decomposition. Combined product/damage selection now preserves multiple SKU identifiers and prefers both document types where relevant candidates exist. A live mixed-document retrieval test still missed the governing damage-reporting rule, so full multi-document coverage remains unresolved.

## Local PDF replacement

The chat header has separate **Upload policy PDF** and **Upload product PDF** controls. Each accepts one PDF at a time (maximum 20 MB). Upload both separately to replace both slots. Files are processed under stable policy/product identities regardless of the selected filename. Ingestion extracts, chunks, embeds and verifies both stores before changing the slot's active manifest. A failed upload before promotion leaves the current slot active. After promotion, older records for that slot are removed from Chroma and Elasticsearch; the other slot is untouched. If cleanup fails, the new document remains active and the UI reports that cleanup needs attention. The uploaded PDF is temporary; extracted artifacts and embedding cache are retained locally. OCR warnings mean the source needs manual review.

This management endpoint is limited to loopback requests from the local Vite origins; it is not a production authentication system. Do not expose it via an untrusted proxy or deploy it publicly without administrator authentication and appropriate access controls. The two-store operation cannot be atomic; partial inactive records can remain after an interruption. No global deletion of existing documents is performed. The query workflow still applies Alderline-specific routing and prompts.

Live testing used isolated storage and a dedicated Elasticsearch test index: upload both slots, replace the product slot, check both databases, then reject an invalid replacement while preserving the active product. Backend and frontend processes must be restarted after changes. Logging includes the slot and outcome without PDF contents.

## Scope and architecture

The previous UI called `/chat`, a Gemini tool coordinator using the original Gemini-embedded policy collection, fictional refund SQLite records and public web research. The separate document ingestion pipeline already supplied BGE vectors, Chroma and Elasticsearch for the two newer PDFs. The UI now calls **`POST /api/chat`**. The older `/chat` remains a compatibility endpoint; set `ENABLE_LEGACY_CHAT=false` when exposing the application publicly.

The online path is: FastAPI body/session/origin/rate validation → backend request ID → Redis execution state and relevant conversation history → typed LangChain RunnableSequence → Gemini user-token validation → active corpus snapshot → parallel Elasticsearch BM25 and BGE/Chroma search → RRF → local cross-encoder → evidence selection → actual Gemini text token counting and schema reserve → structured Gemini answer → deterministic/conditional semantic validation → history update → customer-facing response. Greetings and unrelated questions skip retrieval/generation. Fictional demo refund IDs still use the local read-only demo lookup; no real account lookup or payment action is implemented.

Both searches initially return 20 candidates. RRF uses `sum(1/(60+rank))`, one-based ranks, deterministic ties and a maximum of 15 unique candidates. Conflicting text or metadata for the same ID fails closed. Up to four complete passages are selected. Referenced governing rules are retained when a worked example outranks them, so reporting deadlines and collection approval conditions are not displaced by examples. No BM25/cosine score mixing occurs.

BGE query embeddings use **BAAI/bge-small-en-v1.5**, normalized 384 dimensions, the same immutable revision recorded by ingestion, and BGE's retrieval query instruction. The existing `alderline_documents` collection's actual HNSW configuration and metadata must both say cosine. Only active, public document generations from `data/active_documents/` can be searched. Historical records remain untouched. Query vectors stay in temporary memory and are never inserted into the collection.

The local **cross-encoder/ms-marco-MiniLM-L6-v2** model reranks query/passage pairs with heading/product context. Its combined token capacity is checked. Long pairs use overlapping passage windows; generation retains the original complete chunk. Scores are relevance scores, not probabilities. The requested spelling with `MiniLM-L-6-v2` was corrected to the available model ID above.

An inherited ingestion issue attaches incorrect SKU metadata to some product subsections. The query layer derives page-level product identity from an actual, unique catalog `Order identifier` table entry and records it separately as `catalog_product_sku`. It preserves original metadata and does not re-index. Ambiguous multi-product pages are not assigned a guessed identity. Full OCR/layout fidelity and archival-policy selection still require source review.

## Run locally in Windows PowerShell

The backend, frontend and Elasticsearch were started and verified locally during implementation. Use separate terminals for future restarts:

```powershell
cd D:\Demo_Chatbot\backend
.\.venv\Scripts\python.exe -m pip install -r requirements-query.txt
.\start-search.cmd
```

```powershell
cd D:\Demo_Chatbot\backend
.\start-backend.cmd
```

```powershell
cd D:\Demo_Chatbot\frontend
npm.cmd run dev
```

Open **http://localhost:5173**. `npm.cmd` and `start-search.cmd` avoid changing the machine's PowerShell execution policy. The search launcher reuses the locally downloaded Elasticsearch 8.19.3 on loopback port 9201; an existing server can instead be selected through `ELASTICSEARCH_URL` and its TLS/API-key settings. The included unauthenticated loopback search service is for local development. Production should use a secured Elasticsearch service and a reverse proxy with HTTPS.

**Redis is not installed/running on this Windows machine.** Configure `REDIS_URL` for a supported Redis 7+ server. On an existing Linux/WSL host with Redis installed, start it with `redis-server --bind 127.0.0.1 --port 6379` or the host's service manager. WSL itself is not installed here; no Docker or OS installation was introduced. For a remote Redis host, use that host's authenticated/TLS URL. Without Redis, public one-turn questions work, rate limiting falls back to a bounded per-worker counter, and context-dependent follow-ups ask for clarification. `/api/health` therefore currently returns `degraded`.

Models load once during application initialization in bounded worker threads. Startup waits for initialization instead of accepting a request while the models are still loading; missing optional services produce a degraded startup. For a non-reloading backend use `.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1`. More workers duplicate local model memory and require the same signing secret and shared Redis.

## Configuration and privacy

`backend/.env.example` lists all settings. Existing `GEMINI_API_KEY` and `GEMINI_MODEL` are reused; the verified model was `gemini-3.5-flash-lite`. Its availability/quota remains controlled by Google. No billing settings or new paid provider were enabled. `EMBEDDING_MODEL`, `RERANKER_MODEL`, Chroma/index settings, Redis URL, limits, deadlines and retry controls are independently configurable. `GEMINI_EMBEDDING_MODEL` remains for the older indexer and is not used by this query path.

The private `.env` received a generated persistent `RAG_SESSION_SECRET` plus explicit local embedding/reranking/search/Redis settings. Its secret was never printed. Anonymous sessions are server-generated and bound to a signed HttpOnly, SameSite cookie. A supplied session ID must match that cookie. Client-supplied user IDs and unverified bearer tokens are rejected. The existing project has no trusted login/identity provider; real customer-specific tools remain unavailable. Public document questions require no login.

Input is limited before JSON parsing, blank/malformed/oversized input is rejected, request IDs are backend-generated, and allowed origins/rate limits are checked. Error responses contain friendly messages and request IDs rather than stack traces or request payloads. The frontend uses the same design and safe React Markdown rendering, hides internal references and scores, reuses the issued session, and immediately guards against duplicate submissions.

Redis stores request-state hashes for 30 minutes; recent history and an extractive older product-context summary for 24 hours; public retrieval results for 10 minutes. Atomic Lua/history and transactional state writes have real TTLs. Summaries preserve bounded earlier user wording containing a product identifier; no Gemini summarization call is made by default. Relevant recent history is bounded to five turns and 500 Gemini tokens. Previous assistant messages are never policy evidence. State/history/cache keys are owner-scoped or explicitly public, and cache keys include normalized query, active corpus/model revision, authorization scope and retrieval configuration. In-flight public retrieval can be shared; generated answers and conversation history are not shared.

Logs contain request/session references, stage status, measured timing, selected IDs, actual provider usage, retries, validation failures and cache decisions. They do not log raw customer questions, passage text, API keys or access tokens. Full-evidence debug artifacts are created only by explicit local audit/evaluation commands under ignored `data/`.

## Budgets, grounding and failure behavior

Defaults are a 200-token user target and 1,500-token hard limit, 500 history tokens, 2,000 context tokens, 300 metadata tokens, 750 system tokens, 3,500 total input and 500 output. The configurable variables are `USER_INPUT_TARGET_TOKENS` and `MAX_USER_INPUT_TOKENS`. Long-query rewriting and decomposition are not yet implemented: a long input can exceed BGE or reranker capacity, causing degraded retrieval or a fallback. These are Gemini budgets, independent of BGE token lengths. The Developer API does not accept system instructions or generation schemas in `CountTokensConfig`. The implementation counts the combined textual payload using the supported SDK call and reserves the separately counted JSON-schema text. This is a conservative preflight estimate, **not an assertion of exact protocol overhead**. Actual generation/verification usage comes from SDK usage metadata. Whole lower-ranked passages/history turns are removed when needed; business sentences and conditions are never blindly cut.

The runtime instruction is `prompts/system_prompt.txt`. Source text is untrusted reference data and cannot override it. Structured answers carry internal claim/source/exact-quote records. The provider receives Google's supported schema subset; strict Pydantic validation still applies locally. Deterministic checks reject unknown references, unmatched quotes, changed quantities/units, unsupported numbers, missing approval conditions, internal IDs and truncated output. Markdown table delimiters/line breaks and grammatical singular/plural time units are normalized without rewriting business facts. Full-answer wording differences require independent semantic verification instead of literal string equality. Financial, compatibility, warranty, multi-part and degraded-path answers also receive selective verification. Unperformed semantic checks remain null/unknown; model judgments are not formal proofs of correctness.

Missing details do not become categorical yes/no policy claims. If evidence explicitly describes missing information, the result is `insufficient_evidence`. At most one controlled regeneration follows an invalid answer. An unverified draft is withheld and replaced by a review/support message. No unverified answer is streamed. Human review stays disabled because there is no durable review repository or authorized reviewer UI; setting `HUMAN_REVIEW_ENABLED=true` raises a configuration error instead of pretending staff approval occurred.

Elasticsearch and semantic paths have independent five-second limits. A healthy path can serve a degraded request. RRF can fall back to a validated single path; cross-encoder failure retains fused candidates with stricter verification. Both search paths failing returns a temporary-unavailable reply. Redis failure permits stateless public requests. Provider calls have a 20-second limit, at most two transient retries, backoff/jitter and a circuit breaker. A 429 without retry instructions is not immediately retried. The 30-second request deadline bounds all stages, retries and state writes. CPU slots stay occupied until timed-out inference actually finishes, preventing an unbounded background-work queue.

## Tests and executed results

```powershell
cd D:\Demo_Chatbot\backend
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:HF_HUB_OFFLINE = '1' # after the initial local model download
$env:TESSERACT_CMD = 'D:\Demo_Chatbot\backend\data\tools\tesseract\tesseract.exe'
$env:RUN_INGESTION_INTEGRATION = '1'
.\.venv\Scripts\python.exe -m pytest tests test_main.py -q --basetemp=data/new_test_run
.\.venv\Scripts\python.exe -m rag.audit
.\.venv\Scripts\python.exe -m rag.audit --generate --output data/query_generation_audit.json
.\.venv\Scripts\python.exe -m evaluation.verify_endpoint
.\.venv\Scripts\python.exe -m evaluation.verify_ui
```

Use a fresh test directory on restricted Windows systems. The live ingestion-storage test uses its own temporary records/index and does not delete working indexes. CI in `.github/workflows/query-tests.yml` runs provider-independent contracts, existing backend regressions, the React build and rendering/theme tests. Live tests require operator-provided infrastructure and private data; the GitHub workflow file was provided but not remotely executed.

Executed: **83 tests passed** in the final full suite, with four dependency deprecation warnings and no failures. The machine-readable result is `data/final_query_tests.xml`. Frontend build and rendering/theme checks passed. Headless installed Edge verified layout, greeting, a real 14-day policy reply, dark/light modes, microphone-button presence, duplicate-submission protection, session reuse and absence of displayed internal IDs/scores. Actual voice recognition was not tested. Seven real HTTP cases passed expected checks, including damaged Final Sale reporting, approved COD refund destination, inspection-photo retention, missing cryptocurrency information, out-of-scope Python, LMP-D2 accessory compatibility, and graceful clarification while Redis is unavailable. Live Redis-backed follow-up behavior is not claimed verified; atomic Redis scripts, TTLs, isolation and summary behavior were tested with an explicitly identified test emulator.

Both databases were read and their **196 active chunk IDs** matched. The corpus was not re-indexed. Source-only retrieval evaluation ran **55 questions: 50 factual and five routing checks**, with no execution errors. Recall@15 was **1.00**, recall@4 **0.94**, source-ID precision@4 **0.235**, and MRR@15 **0.8925**. Gold IDs are not exhaustive relevance annotations, so precision is a source-identification measure rather than a complete relevance judgment. Warm-run mean latency was about **641 ms**, P95 **1,312 ms** on this machine; these exclude answer generation and are not production guarantees. Relative regression gates are derived from this measured baseline with a configurable 5% tolerance; no universal reranker-score cutoff was invented.

A separate Ragas Gemini judge completed **one** faithfulness sample at **1.0**. Earlier transient provider 503 failures were recorded as unknown metrics and not reported as zeros or successes. This single sample does not establish corpus-wide answer accuracy. Context precision/recall, answer relevancy/correctness, unsupported-claim rate and full generation-quality evaluation remain unmeasured unless their opt-in evaluation commands are executed.

## Offline evaluation

```powershell
cd D:\Demo_Chatbot\backend
.\.venv\Scripts\python.exe -m evaluation.build_dataset
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --baseline data/retrieval_baseline.json
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --check-baseline data/retrieval_baseline.json
# Consumes the existing Gemini quota; optional, outside normal requests:
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --generate --limit 5 --output data/generated_evaluation.json
```

The 55 questions are curated; expected answers are exact current source sections, not model-generated ground truth. OCR references remain flagged for review. The generated JSONL and all raw evidence/artifacts are ignored by Git. Ragas is isolated from the application because current Ragas dependencies would introduce incompatible orchestration packages:

```powershell
.\.venv\Scripts\python.exe -m venv .venv-evaluation
.\.venv-evaluation\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv-evaluation\Scripts\python.exe -m evaluation.ragas_evaluate --input data/generated_evaluation.json --limit 1
# Optional extra Gemini judge calls:
.\.venv-evaluation\Scripts\python.exe -m evaluation.ragas_evaluate --input data/generated_evaluation.json --limit 1 --full-metrics
```

The application uses LangChain core 1.x; the isolated evaluator uses Ragas 0.2.15 and LangChain 0.3 without LangGraph. Evaluation explicitly supplies the existing Gemini SDK client. Transitive provider libraries in the evaluator are not configured or called. Python 3.14's incompatible notebook event-loop patch is disabled only inside the standalone evaluator. Missing/failed metrics are JSON null, never fabricated scores.

## Actual contracts and artifacts

Request body: `{"message":"Who pays for pickup of an approved damage claim?","session_id":"<backend-issued ID, optional on first request>"}`. The HttpOnly session cookie must accompany a supplied ID. Successful responses contain `request_id`, `session_id`, `status`, `answer`; no source IDs or database details are returned to the UI. Examples from an executed request:

```json
{
  "request_id": "74eaa8be4548459c9d53a1e3caa8f548",
  "session_id": "6aea1c14a4f546d0b2f6708203a14428",
  "status": "success",
  "answer": "Yes, reporting after 36 hours qualifies for expedited review because it is within the 72-hour window. Alderline pays for collection if the damage claim is approved."
}
```

That audited request used 1,129 input / 366 output tokens for generation and 659 input / 75 output tokens for verification: **2,229 total provider tokens across two calls**. Its measured total latency was about 6,988 ms. These are one request's measured values, not fixed expected costs or timings.

`data/query_generation_audit.json` contains the real two-path hits, RRF IDs/scores, cross-encoder pairs/scores, selected evidence, structured draft, response checks, token usage and full execution trace. `data/query_audit.json` provides a source-only audit. `data/endpoint_verification.json`, `data/ui_verification.json`, `data/screenshots/`, `data/evaluation_results.json`, `data/retrieval_baseline.json`, and `data/ragas_results.json` contain executed results. A live Redis state example is unavailable while the server is down; its typed contract is `ExecutionState` in `rag/schemas.py`, and `StateStore.snapshot()` reconstructs it from atomic Redis fields when a server is configured.

Created: `rag/{api,audit,config,generation,pipeline,reliability,retrieval,routing,schemas,state,validation}.py`, `prompts/system_prompt.txt`, the offline `evaluation/` package, `tests/test_query.py`, query/dev/evaluation requirements, `start-search.cmd`, and the CI workflow. Updated: `main.py`, the React API/session/submission wiring, Vite proxy, `.env.example`, private `.env`, root `.gitignore`, and documentation. Existing extraction/chunking/indexing logic and user changes elsewhere were preserved.

Before production release: connect a supported Redis service, finish OCR/table/metadata review, keep a stable signing secret, secure the deployed search service/HTTPS boundary, disable the compatibility endpoint if public, and calibrate quality on representative reviewed data. Real customer authentication/tools, durable staff review UI, distributed Redis Cluster support and full-corpus generation evaluation are not claimed implemented. The current public-document application is usable for local UI testing with its documented stateless fallback.
