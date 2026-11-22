# 🔎 Dual RAG Document Analyser

Upload documents once, then ask questions through **two retrieval pipelines at the same time** and watch every backend step on screen.

| | Pipeline | Stores the document as | Best for |
|---|---|---|---|
| **Option 1** | Vector RAG (you choose the RAG type: Self, Corrective, Fusion or BM25) | Text passages in **FAISS** | Questions answered by a passage of text |
| **Option 2** | Knowledge-graph RAG | Entities and relations in **Neo4j AuraDB** | Questions about named things and how they connect |
| **Both** | Runs both in parallel, then merges the two answers | Both stores | Comparing methods, or cross-checking an answer |

**Stack:** Streamlit (frontend) · FastAPI (backend) · LangChain · FAISS + BM25 · Neo4j AuraDB · OpenAI / Anthropic / Gemini

---

## 1. What the user sees (application design from the user's side)

### The journey

```
 ① UPLOAD            ② CHOOSE               ③ ASK               ④ WATCH              ⑤ READ
 ───────────         ─────────────          ──────────          ───────────────      ─────────────
 Sidebar:            Main area:             Type a question     A stage tracker      The answer,
 drop PDF/DOCX/      • Pipeline:            in the search       per pipeline         plus Sources
 TXT/MD files,         Option 1 / 2 / Both  box and press Run   ⚪ pending           (file + page)
 tick which          • RAG type (if                             ⏳ running           and Graph facts
 index to build,       Option 1 is used)                        ✅ done + time
 press Process       • AI model (sidebar)                       ⏭️ skipped
```

### What each screen area does

| Area | What you do there |
|---|---|
| **Sidebar → AI model** | Pick the chat model. A model appears only if its API key is in `.env`. |
| **Sidebar → Upload documents** | Add files, tick **Build Option 1 index** and/or **Build Option 2 graph**, press **Process files**. A live tracker shows each file moving through its stages. |
| **Sidebar → Knowledge base** | See every document and how many chunks it has in each option. Delete one document, or clear Option 1 or Option 2. |
| **Pipeline selector** | **Option 1**, **Option 2**, or **Run both and compare**. |
| **RAG type dropdown** | Appears when Option 1 is involved. A one-line help text explains the chosen type. |
| **Search box** | Your question. Press **Run ▶**. |
| **Stage trackers** | One per pipeline (side by side when running both), plus a **Merge** tracker. Each step shows its time and a detail such as "3 of 4 passages judged relevant". |
| **Answer area** | The answer, a **📚 Sources** box (document and page) and, for Option 2, **🕸 Graph facts**. |

The last run stays on screen when you change a setting, so you can compare it with the next one.

### The four RAG types you can choose in Option 1

| RAG type | What it does | Stages you will see |
|---|---|---|
| **BM25** | Classic keyword search. Fast; good when exact words, names or numbers matter. | Keyword search → Generate answer |
| **Fusion RAG** | Writes several versions of your question, searches each, merges the rankings (RRF). | Write query variations → Search each variation → Fuse rankings → Generate answer |
| **Corrective RAG** | Grades the retrieved passages. If none are relevant, rewrites the query and searches again. | Retrieve → Grade each passage → Rewrite query and retry (only if needed) → Generate answer |
| **Self RAG** | Decides whether it needs the documents at all, checks relevance, then checks its own answer is supported. | Decide if documents are needed → Retrieve → Check relevance → Generate → Check the answer is supported |

### Option 2 stages (knowledge graph)

Find entities in the question → Match entities in the graph → Follow relations → Collect source passages → Generate answer

### Upload stages (per file)

Extract text → Clean and split → Embed and save (Option 1) → Extract entities (Option 2) → Write to Neo4j (Option 2)

---

## 2. Architecture

```
                                   👤 User
                                     │
        ┌────────────────────────────▼───────────────────────────────┐
        │  1 · FRONTEND  (Streamlit, frontend.py)                     │
        │  Upload · Pipeline choice · RAG type · Search box           │
        │  Live stage tracker · Answer · Sources · Graph facts        │
        └────────────────────────────┬───────────────────────────────┘
                 REST: /upload  /ask   │   streamed events (one JSON line per step)
        ┌────────────────────────────▼───────────────────────────────┐
        │  2 · BACKEND  (FastAPI + LangChain, backend.py)             │
        │                                                             │
        │  UPLOAD:  Extract → Clean+split (1000/200) ─┬→ Embed → FAISS      (Option 1)
        │                                             └→ LLM reads chunks → entities
        │                                                + relations → Neo4j (Option 2)
        │                                                             │
        │  ASK:     ┌─ Option 1: BM25 | Fusion | Corrective | Self ─┐ │
        │           │   (hybrid = vector + BM25, merged with RRF)    │ │  in parallel
        │           └─ Option 2: entities → graph → passages ───────┘ │  when "Both"
        │                              ↓                              │
        │                    LLM answer (+ Merge step if "Both")      │
        └──────────────┬───────────────────────────────┬─────────────┘
                       │                               │
              ┌────────▼────────┐             ┌────────▼──────────────┐
              │ faiss_index/    │             │ Neo4j AuraDB           │
              │ vectors + text  │             │ graph + full-text index│
              └─────────────────┘             └───────────────────────┘
                       │
              ┌────────▼────────────────────────────────────┐
              │ LLM and embedding providers (OpenAI /        │
              │ Anthropic / Gemini), chosen by the API keys  │
              └──────────────────────────────────────────────┘
```

### How the live tracker works

The backend never makes the screen wait for the whole answer. It sends **one JSON line per event** while it works:

```json
{"event": "plan",   "track": "vector", "stages": [{"id": "retrieve", "label": "Retrieve passages"}, ...]}
{"event": "stage",  "track": "vector", "stage": "retrieve", "status": "running"}
{"event": "stage",  "track": "vector", "stage": "retrieve", "status": "done", "detail": "4 passages", "ms": 412}
{"event": "answer", "track": "vector", "answer": "...", "sources": [...], "facts": []}
{"event": "error",  "track": "graph",  "message": "..."}
{"event": "done"}
```

The frontend draws the `plan` first (all steps pending), then updates each step as its `stage` events arrive. `track` is `vector`, `graph` or `merge`; for uploads it is the file name. If one pipeline fails when running both, the other still answers and the merge step is skipped.

### Option 2 graph model (Neo4j)

```
(:Document {name}) -[:HAS_CHUNK]-> (:Chunk {id, text, doc, page}) -[:MENTIONS]-> (:Entity {key, name, type})
(:Entity) -[:RELATED {rel, doc}]-> (:Entity)
```

Constraints: unique `Document.name`, `Chunk.id`, `Entity.key`. Full-text indexes: `entity_names` and `chunk_text`. Created automatically on the first upload.

---

## 3. Project structure

```
GEN AI APP - 1\
├── backend.py          FastAPI + LangChain: both pipelines, upload, document management
├── frontend.py         Streamlit screen with the live stage tracker
├── requirements.txt
├── .env                your keys and Neo4j details (never commit this)
├── neo4j_check.py      optional: step-by-step Neo4j connection test
├── faiss_index\        created automatically (Option 1 store)
└── .gitignore          must contain: .env, faiss_index/, venv/, __pycache__/
```

---

## 4. Setup (Windows PowerShell)

You need **Python 3.10 or newer** and at least one AI key (OpenAI is needed for the default embeddings).

```powershell
cd "C:\path\to\GEN AI APP - 1"
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

`requirements.txt`:

```text
fastapi
uvicorn
python-multipart
python-dotenv
requests
streamlit>=1.40
langchain
langchain-core
langchain-community
langchain-text-splitters
langchain-openai
langchain-anthropic
langchain-google-genai
faiss-cpu
pypdf
docx2txt
rank_bm25
neo4j
```

### The `.env` file

```env
# ---- AI keys (add only the ones you have) ----
OPENAI_API_KEY=sk-your-openai-key
ANTHROPIC_API_KEY=
GOOGLE_API_KEY=

# ---- Embeddings for Option 1: openai or gemini ----
EMBEDDING_PROVIDER=openai

# ---- Neo4j AuraDB for Option 2 ----
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-neo4j-password
NEO4J_DATABASE=neo4j

# ---- Tuning ----
TOP_K=4
GRAPH_MAX_CHUNKS=120
GRAPH_WORKERS=4
```

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY` | Models whose key is missing are hidden from the dropdown. |
| `EMBEDDING_PROVIDER` | `openai` or `gemini`. Changing it later means clearing Option 1 and uploading again. |
| `NEO4J_*` | From the credentials file Aura gives you when the instance is created. Without them, Option 2 is disabled and Option 1 still works. |
| `TOP_K` | Passages sent to the model per question. |
| `GRAPH_MAX_CHUNKS` | Maximum chunks per document that the model reads to build the graph (controls cost and time). Evenly spaced sample. |
| `GRAPH_WORKERS` | How many chunks are read in parallel. |

> ⚠️ **Never commit `.env`.** If a key is ever pushed to GitHub, delete it in your provider's dashboard and create a new one.

### Getting Neo4j (Option 2)

1. Create an **AuraDB Free** instance at <https://console.neo4j.io>.
2. Save the credentials file when it is shown (the password appears only once).
3. Copy the URI, username, password and database name into `.env`. The URI starts with `neo4j+s://`.
4. A free instance **pauses when idle**. Resume it in the console before use.
5. Check the connection: `python neo4j_check.py` (see Troubleshooting).

---

## 5. Run

Use two terminals, both in the project folder with `venv` activated.

**Terminal 1: backend**

```powershell
python -m uvicorn backend:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2: frontend**

```powershell
python -m streamlit run frontend.py --server.address 127.0.0.1 --server.port 8501
```

Open <http://127.0.0.1:8501>. If you built `faiss_index` earlier with a different embedding provider, delete that folder first.

### First-run checklist

1. Open <http://127.0.0.1:8000/status>. You should see your models, the four RAG types and `"neo4j_ok": true`.
2. Upload one short PDF with both boxes ticked and press **Process files**. Five stages tick off.
3. In the Neo4j console run `MATCH (n) RETURN n LIMIT 25` to see the graph.
4. Choose **Option 1 → Corrective RAG** and ask a question. Watch the grading step.
5. Choose **Option 2** and ask about a specific scheme, name or amount.
6. Choose **Run both and compare**. Two trackers run side by side, then the Merge step.
7. Ask something the document does not cover. Both options should say they cannot find it.

---

## 6. API reference

Interactive docs: <http://127.0.0.1:8000/docs>

| Method | Path | Purpose |
|---|---|---|
| POST | `/upload` | Upload files (`files`, `build_vector`, `build_graph`, `model_name`). Streams stage events per file. |
| POST | `/ask` | `{question, option: vector\|graph\|both, rag_type: self\|corrective\|fusion\|bm25, model_name, top_k}`. Streams stage events, then the answer. |
| GET | `/documents` | Documents in each store with chunk counts. |
| DELETE | `/documents/{name}?store=vector\|graph\|both` | Remove one document. |
| DELETE | `/reset?store=vector\|graph\|both` | Clear a store. |
| GET | `/status` | Models, RAG types, embedding key state and Neo4j connection state. |

---

## 7. Cost, speed and limits

- **Option 2 uploads use model calls.** Every chunk the model reads is one call, up to `GRAPH_MAX_CHUNKS` per document. Lower it for a quick test. Chunks beyond the cap are still stored and found by full-text search, but add no entities.
- **"Run both" makes several calls per question:** each option's own calls plus one merge call. Corrective and Self RAG add a few more.
- **Self RAG and Corrective RAG are prompt-based versions.** They follow the same ideas as the research methods but use model prompts, and Corrective RAG rewrites the query instead of searching the web.
- **Graph search follows one hop:** the entities in your question and their direct relations. Questions needing longer chains may need a deeper query.
- **Graph quality depends on the extraction prompt and the model.** Tune `EXTRACT_TEMPLATE` in `backend.py` if entities look messy.
- **Answers appear all at once.** The live part is the stage tracker.
- **No login.** Anyone who can open the screen can use it and delete documents. Run it on your own machine or add authentication before sharing.
- **Scanned (image-only) PDFs** have no readable text. Run OCR on them first.
- **Uploading the same file name again** is skipped, including twice in one batch.
- **Question types:** the backend rejects an unknown pipeline or RAG type with a clear message.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| **"Option 2 needs Neo4j: Unable to retrieve routing information"** | The driver reached no working server. Run `python neo4j_check.py`. Usual causes: the Aura instance is paused (Resume it), port 7687 is blocked by a VPN or firewall (try a mobile hotspot), or the URI is wrong. |
| "Backend offline" | Start Terminal 1 first and check <http://127.0.0.1:8000/status>. |
| "No chat model available" | Add at least one API key to `.env` and restart the backend. |
| "…index was built with 'openai' embeddings but EMBEDDING_PROVIDER is…" | Clear Option 1 (sidebar → Knowledge base → Clear Option 1) and upload again, or switch the setting back. |
| A model says "not found" | Model IDs change. Edit `MODEL_CATALOG` in `backend.py`. |
| Index error right after the first upload | Index creation can lag a few seconds. Run the step again. |
| Tracker updates arrive in one burst at the end | Report it; the screen's stream reading may need a smaller chunk size. |
| `Authentication failed` for Neo4j | Wrong username or password. Use the credentials file, or reset the password in the Aura console. |

### Checking the Neo4j connection

`neo4j_check.py` tests, in order: settings in `.env`, DNS and the database port, driver login (also trying `neo4j+ssc://` and `bolt+s://` if your address fails), database name and version, a temporary read/write node, and the constraints, full-text index and vector index the app needs. Run it from the folder that contains `.env`:

```powershell
python neo4j_check.py
```

---

## 9. Status and what is not included

- The backend event flow (all four RAG types, the graph pipeline, "both" with merge, upload stages, error paths) and the frontend tracker were tested with stand-ins for FastAPI, LangChain, FAISS and Neo4j. Real FAISS, Neo4j and model calls are covered by the first-run checklist above, so treat the first launch as a test.
- `evaluate.py` from the earlier single-pipeline version no longer fits: it was written for the old `/retrieve` and `/generate-stream` endpoints. It would need rewriting against `/ask`.
- The `logs/` folder from the earlier version is not used.

---

## 10. Tech stack

Python · Streamlit · FastAPI · LangChain · FAISS · BM25 (`rank_bm25`) · Neo4j AuraDB · OpenAI / Anthropic / Gemini