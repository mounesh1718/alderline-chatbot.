# Scalability verification — 12 December 2026

## Scope and measurement limits

The load harness `evaluation/scalability_benchmark.py` invokes the real FastAPI `/api/chat` ASGI route and real local Elasticsearch, Chroma, BGE and cross-encoder models. Gemini generation and token counting are stubbed, Redis is emulated with fakeredis, and no answer quality is implied by the stub. The test does not use real network transport, multiple server workers, or a production Redis server. It uses four fixed public questions; repeated questions make cache rates unusually high. The first phase includes four distinct cold queries followed by repeats, and is therefore mixed rather than entirely cold. No warm-up time is included in request timings. CPU is one process-wide sample, can exceed 100% on multicore systems, and is not a peak. RSS is a single sample and excludes Elasticsearch, Redis and ingestion processes. Eight samples per phase are too few for a statistically meaningful p95.

## Same workload, before and after

Two concurrent clients, eight requests per phase, 16 total, no requests failed or returned a fallback. Baseline `data/scalability_before.json`; after `data/scalability_final.json`. A temporary benchmark-only increase of the per-IP quota was subsequently added for the four-client run; the two-client runs did not exceed the actual default quota.

| Measure | Before | After |
|---|---:|---:|
| Mixed-cold p50 / p95 (ms) | 993 / 1,569 | 201 / 970 |
| Warm p50 / p95 (ms) | 699 / 1,146 | 27 / 36 |
| Overall requests/second | 1.62 | 7.69 |
| Retrieval cache hits mixed-cold / warm | 4/8 / 8/8 | 4/8 / 8/8 |
| Worker RSS (MB) | 851 | 837 |
| Worker CPU sample (%) | 181 | 130 |

The change caches successful reranker output in a bounded in-process LRU keyed by the complete query, corpus fingerprint, reranker model and candidate records. It copies cached objects before use; it excludes degraded and sensitive queries. Models remain process-local, and restart clears the cache. Tests check identical ranked records on a hit and invalidation after a changed active manifest. Sensitive queries are not shared between in-flight sessions or placed in the new cache. Cancellation now records terminal state before propagating cancellation.

Four concurrent clients, 16 requests per phase, benchmark-only per-IP limit 1,000/minute: overall 9.89 requests/s, mixed-cold p50/p95 51/2,006 ms, warm p50/p95 37/52 ms, no HTTP errors or fallbacks, RSS 837 MB. The earlier four-client attempt hit the normal shared loopback IP rate limit and is not a capacity measurement; it is retained in `data/scalability_concurrency4.json` for transparency.

In an additional post-change run, an isolated process extracted both 10-page PDFs while the same 16 requests were sent. All 16 responses completed while that process was alive, zero errors/fallbacks, mixed-cold p50/p95 214/952 ms, warm 20/23 ms, and 7.91 requests/s. The ingestion report shows both PDFs `extracted_needs_review`. This proves process overlap, not that every request overlapped CPU-intensive OCR or indexing; no matching pre-change ingestion experiment was captured.

## Correctness and outstanding risks

| Issue | Evidence and impact | Action/status |
|---|---|---|
| Repeated reranking | Every fused-cache hit previously repeated local cross-encoder inference. | Fixed with bounded exact-input cache; 46 query tests passed and cache invalidation checked with emulated Redis. |
| Sensitive in-flight sharing | Previously even queries excluded from public cache could share an in-flight task across sessions. | Fixed: sensitive queries run independently and are not stored in the rerank cache; simulated concurrent test passed. |
| Cancelled execution state | Cancellation bypassed the normal terminal update. | Fixed terminal cancellation state; simulated Redis test passed. |
| Quality and multi-document answer | Source-ID evaluation: 55 cases, 50 factual, recall@15 1.00, recall@4 1.00, MRR@15 .8925, 5/5 routing, no retrieval errors (`data/scalability_retrieval_after.json`). Gold IDs are not exhaustive. The existing combined SKU/damage audit did not find the governing damage rule among selected passages. | No claim of answer correctness or complete multi-document coverage; query decomposition/evidence coverage requires work. OCR references still need visual review. |
| Provider | One live Gemini token count returned HTTP 400 invalid API key. | Live answer, real Gemini latency/tokens and passage delivery are unverified; replace key privately. |
| Redis and concurrency | Redis Cloud was separately pinged and temporary-key session isolation/recovery tested earlier; this load harness uses an emulator. Backend has no request idempotency; same-session overlapping requests can observe stale history or append in completion order. | Implement distributed session ordering and explicit session-scoped idempotency before claiming safe retry behavior. |
| Scaling storage | Chroma is `PersistentClient` with an on-disk local directory, while upload/index operations write to that storage from the backend process. The CLI file lock only coordinates ingestion sharing one local directory. | Do not assume concurrent multi-process writers or horizontally scaled hosts are supported; use a single writer or a properly deployed shared Chroma service and test it. |
| Queueing and resource limits | One bounded executor controls inference, but semaphore waiters and ASGI connections have no admission limit. Warm worker RSS is about 0.8 GiB; each worker loads its own models. | Add bounded admission/backpressure and load-test memory/CPU before more workers. The present measurements do not establish which resource saturates first. |
| Monitoring and tests | Trace has stage timings, Gemini usage where returned, retries and validation errors. `97 passed, 2 skipped` in the full local suite; isolated live ingestion/replacement tests previously passed. | Real service fault injection, Redis recovery under concurrency, end-to-end token budget boundaries, sustained load, and rates/alerts remain unverified. Do not use the small benchmark as a production SLA. |

Run benchmark: `cd D:\Demo_Chatbot\backend`, set `$env:HF_HUB_OFFLINE='1'`, then `.\.venv\Scripts\python.exe -m evaluation.scalability_benchmark --output data/scalability_new.json --samples 8 --concurrency 2`. Add `--ingest` to run the two PDF extraction processes in the isolated benchmark data directory. Extraction caches may make repeated ingestion experiments incomparable; use a fresh isolated directory before benchmarking again.
