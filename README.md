# Demo Chatbot

A chatbot that answers questions using the Alderline Store Policy Handbook and Product Catalog and Care Guide. The current UI workflow is documented in [the query pipeline guide](backend/QUERY_PIPELINE.md).

- **Frontend:** React + Vite + JavaScript + CSS (`frontend/`)
- **Backend:** Python + FastAPI + Pydantic (`backend/`)
- **Model:** Gemini (default `gemini-3.5-flash-lite`), called through the Google GenAI SDK
- **Retrieval:** local BGE embeddings, Chroma cosine search, Elasticsearch BM25, reciprocal rank fusion and MiniLM cross-encoder reranking
- **Compatibility tools:** the original `/chat` endpoint retains policy search, fictional SQLite refund lookup and public Google Search-grounded research

## Compatibility tool-demo request flow (`/chat`)

```
 Browser (React, http://localhost:5173)
   │  1. You type a message and press Send.
   │     App.jsx adds it to the chat (React state) and shows "Thinking…".
   │  2. fetch("POST /chat", { message, history })
   ▼
 Vite dev server (port 5173)
   │  3. The proxy in vite.config.js forwards /chat to port 8000.
   ▼
 FastAPI (backend/main.py, port 8000)
   │  4. Pydantic checks the body. A blank message stops here (HTTP 422).
   │  5. Gemini selects policy search, demo refund lookup, or public research.
   │  6. FastAPI validates and executes requested tools, then Gemini answers.
   ▼
 Gemini API
   │  7. Returns the model's answer.
   ▼
 FastAPI returns {"reply": "...", "sources": [...]} (or an error)
   ▼
 React adds the reply to the chat, or shows the error in a red box.
```

Things to notice:

- **Follow-up questions:** The backend uses recent conversation history as context; policy claims must still be supported by retrieved passages.
- **Chat history lives only in React state.** Refreshing the page clears the conversation. The policy index persists locally in `backend/chroma_data/`.
- **Sources come from tool metadata.** Citations identify policy sections and pages or grounded public-web links.
- **The API key stays on the server.** The browser never sees it. It only talks to `/chat`.
- **Why the proxy?** The browser only talks to port 5173, so the backend doesn't need any CORS setup.

## Files

| File | What it does |
|---|---|
| `backend/main.py` | The `POST /chat` endpoint: validation, the model call and error handling |
| `backend/index_chunks.py` | Creates the local policy index from `chunks.json` |
| `backend/.env.example` | Template for your API key and model name |
| `backend/requirements.txt` | Python packages |
| `frontend/src/App.jsx` | Chat screen: history, input, Send button, loading state, errors |
| `frontend/src/App.css` | Styles |
| `frontend/vite.config.js` | Dev server and the `/chat` proxy |

## Setup (Windows PowerShell, one time)

You need Python 3.10+ and Node.js 20+. Create a Gemini API key at https://aistudio.google.com/apikey. Availability and free usage limits depend on your Google account and model.

### Backend

```powershell
cd D:\Demo_Chatbot\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env # Only if .env does not already exist
notepad .env
```

In Notepad, paste your Gemini key after `GEMINI_API_KEY=` and save. Keep `.env` private. The main model uses `GEMINI_MODEL`; the independent search helper uses `GEMINI_SEARCH_MODEL`; indexing and retrieval share `GEMINI_EMBEDDING_MODEL`. Changing the embedding model requires a compatible index to be rebuilt.

Initialize fictional refund records (safe to repeat; existing records are not overwritten):

```powershell
.\.venv\Scripts\python.exe refund_store.py
```

The existing `backend/chroma_data/` collection must be present before chatting. To rebuild a missing index from `chunks.json`, run `.\.venv\Scripts\python.exe index_chunks.py` in `backend`; this makes Gemini embedding requests.

> If `Activate.ps1` says "running scripts is disabled", run this once in that window and then try again:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

### Frontend

```powershell
cd D:\Demo_Chatbot\frontend
npm install
```

> If PowerShell blocks `npm` with the same "scripts is disabled" error, use `npm.cmd install` (and `npm.cmd run dev` below).

## Run (two PowerShell windows)

**Window 1: backend**

```powershell
cd D:\Demo_Chatbot\backend
.\.venv\Scripts\Activate.ps1
uvicorn main:app --reload --port 8000
```

**Window 2: frontend**

```powershell
cd D:\Demo_Chatbot\frontend
npm run dev
```

Open http://localhost:5173 in your browser.

If you change `.env`, stop the backend with Ctrl+C and start it again.

The `R102`, `R103`, and `R104` refund records are **demo data**, not real customer records. Public Google Search grounding may need separate quota or billing. The search helper receives a public query only and refuses queries that appear to contain customer details.

The backend terminal shows request IDs, model and tool stages, source counts, and safe error types or HTTP codes. It does not log questions, API keys, refund IDs, or model responses. HTTP 429 from the search helper means Google rejected the request due to quota or rate limits; check your project in Google AI Studio.

Run local mocked checks with `.\.venv\Scripts\python.exe -m unittest -v test_main` in `backend`, and `node test-sources.mjs` in `frontend`. To run live Gemini tool checks, use `.\.venv\Scripts\python.exe verify_live_tools.py` in `backend`; these requests can consume API quota. Add `--regression` to run only the policy regression questions.

## Testing

### In the browser

1. Ask `Can I send my order back after five days if I changed my mind?` Check for the 14-day window and a page 1 source.
2. Ask `Can I report a damaged Final Sale item?` Check for the damage-reporting exception and its sources.
3. Ask `Do you refund in cryptocurrency?` The reply should say the information could not be verified, with no sources.

### From PowerShell (a third window, with both servers running)

These go through the Vite proxy on port 5173, just like the browser does. To skip the proxy and call the backend directly, use `http://127.0.0.1:8000/chat` instead.

**1. Policy question**

```powershell
$body = @{ message = "Can I send my order back after five days if I changed my mind?"; history = @() } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:5173/chat -Method Post -ContentType "application/json" -Body $body
```

Expected: an object with `reply` and `sources` fields, including the page 1 return window.

**2. Unsupported question**

```powershell
$body = @{ message = "Do you refund in cryptocurrency?"; history = @() } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:5173/chat -Method Post -ContentType "application/json" -Body $body
```

Expected: `I couldn't confirm that from the Alderline policy.` and an empty `sources` array.

**3. Blank message (should be rejected)**

```powershell
$body = @{ message = "   "; history = @() } | ConvertTo-Json
try {
  Invoke-RestMethod -Uri http://localhost:5173/chat -Method Post -ContentType "application/json" -Body $body
} catch {
  "Status: " + $_.Exception.Response.StatusCode.value__
  $_.ErrorDetails.Message
}
```

Expected: `Status: 422` and a body containing `"msg":"Value error, Message cannot be blank."`. The model is never called.

You can also try the API in your browser at http://127.0.0.1:8000/docs. FastAPI generates this page automatically.

## Errors you might see in the chat

| Message | Cause |
|---|---|
| I couldn't check the policy right now… | Check the Gemini key, quota, network, and local Chroma index, then retry |
| Request failed (status 502)… Is the backend running…? | The frontend is running but the backend isn't |

## Settings

- **Model:** `GEMINI_MODEL` in `backend/.env` (default `gemini-3.5-flash-lite`).
- **System instruction and timeout:** constants at the top of `backend/main.py`.

## Not included (on purpose)

No document uploads, login, or admin panel. Replies support Markdown formatting, and cited policy sources can be expanded below each answer.
## Online hybrid RAG workflow

The React app now uses `/api/chat` with the BGE/Chroma + Elasticsearch workflow. See [the query pipeline guide](backend/QUERY_PIPELINE.md) for architecture, environment settings, service commands, actual verification artifacts and deployment limitations. The original `/chat` tool-demo endpoint remains available behind `ENABLE_LEGACY_CHAT` for compatibility.
