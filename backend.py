import json
import os
import queue
import re
import shutil
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from neo4j import GraphDatabase
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ====================================================================
# SETTINGS
# ====================================================================
TOP_K = int(os.getenv("TOP_K", "4"))
GRAPH_MAX_CHUNKS = int(os.getenv("GRAPH_MAX_CHUNKS", "120"))
GRAPH_WORKERS = int(os.getenv("GRAPH_WORKERS", "4"))
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()

NEO4J_URI = os.getenv("NEO4J_URI", "").strip()
NEO4J_USER = os.getenv("NEO4J_USERNAME", "neo4j").strip()
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "").strip()
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j").strip()

EMBEDDING_CONFIG = {
    "openai": {"key_env": "OPENAI_API_KEY", "model": "text-embedding-3-small"},
    "gemini": {"key_env": "GOOGLE_API_KEY", "model": "models/gemini-embedding-001"},
}
if EMBEDDING_PROVIDER not in EMBEDDING_CONFIG:
    raise RuntimeError("EMBEDDING_PROVIDER in .env must be 'openai' or 'gemini'.")

KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GOOGLE_API_KEY"}
MODEL_CATALOG = [   # edit this list if a model id changes
    {"label": "GPT-4.1", "id": "gpt-4.1", "provider": "openai"},
    {"label": "GPT-4o", "id": "gpt-4o", "provider": "openai"},
    {"label": "GPT-4o mini", "id": "gpt-4o-mini", "provider": "openai"},
    {"label": "Claude Sonnet 5.5", "id": "claude-sonnet-5-5", "provider": "anthropic"},
    {"label": "Gemini 2.5 Flash", "id": "gemini-2.5-flash", "provider": "gemini"},
]

RAG_TYPES = {
    "self": "Self RAG",
    "corrective": "Corrective RAG",
    "fusion": "Fusion RAG",
    "bm25": "BM25",
}

FAISS_FOLDER = "faiss_index"
MARKER_FILE = os.path.join(FAISS_FOLDER, "provider.txt")
SUPPORTED = {".pdf", ".docx", ".txt", ".md"}

app = FastAPI(title="Dual RAG API", version="5.0")

# ====================================================================
# PROMPTS
# ====================================================================
ANSWER_TEMPLATE = """You are a helpful assistant answering questions about the user's documents.
Answer ONLY from the context below. Be clear and well organised, and mention document names when useful.
If the answer is not in the context, say: "I cannot find that information in the uploaded documents."

Context:
{context}

Question: {question}"""

GRAPH_ANSWER_TEMPLATE = """You are a helpful assistant answering questions about the user's documents.
You are given facts from a knowledge graph and the source passages they came from.
Answer ONLY from them. Be clear and well organised, and mention document names when useful.
If the answer is not there, say: "I cannot find that information in the uploaded documents."

Graph facts:
{facts}

Source passages:
{context}

Question: {question}"""

DIRECT_TEMPLATE = """Answer briefly and politely. No documents were consulted for this reply.

Question: {q}"""

DECIDE_TEMPLATE = """Decide whether answering this question requires looking things up in the user's
uploaded documents. Reply with exactly RETRIEVE or NO_RETRIEVE.
Greetings and small talk need NO_RETRIEVE. Questions about facts, rules, numbers or content need RETRIEVE.

Question: {q}"""

GRADE_TEMPLATE = """For each passage decide whether it contains information that helps answer the question.
Return ONLY a JSON list with one word per passage, in order: "relevant" or "irrelevant".

Question: {q}

Passages:
{passages}"""

REWRITE_TEMPLATE = """The search below found no relevant passages. Rewrite the question as a better search
query, using different keywords and likely document wording. Return only the query.

Question: {q}"""

VARIANTS_TEMPLATE = """Write 3 different search queries, worded differently, that would find the answer
to this question. One per line, no numbering.

Question: {q}"""

VERIFY_TEMPLATE = """Check whether every claim in the answer is supported by the context.
Reply with exactly SUPPORTED, or UNSUPPORTED: followed by a short reason.

Context:
{context}

Answer:
{answer}"""

REVISE_TEMPLATE = """Rewrite the draft answer so it contains only claims supported by the context.
Problem found: {issue}

Context:
{context}

Question: {question}

Draft answer:
{answer}"""

TERMS_TEMPLATE = """List up to 6 key entities, names, numbers or terms from the question that would appear
in a document knowledge graph. Return ONLY a JSON list of strings.

Question: {q}"""

EXTRACT_TEMPLATE = """Extract a knowledge graph from the text.
Return ONLY JSON in exactly this shape:
{{"entities": [{{"name": "...", "type": "..."}}], "relations": [{{"source": "...", "relation": "...", "target": "..."}}]}}
Rules:
- Entity types: Scheme, Organisation, Person, Place, Amount, Percentage, Date, Condition, Document, Concept.
- Use short names exactly as written in the text. At most 15 entities and 15 relations.
- Relations are short verb phrases such as "provides", "funded by", "applies to", "eligible if".
- Use only information in the text.

Text:
{text}"""

MERGE_TEMPLATE = """Two systems answered the same question using different methods.
Option 1 used vector retrieval over passages. Option 2 used a knowledge graph.
Write one final answer. Keep facts both agree on, say clearly where they disagree or where only one
has information, and use only facts present in the two answers.

Question: {q}

Answer from Option 1:
{a}

Answer from Option 2:
{b}"""

# ====================================================================
# STAGE PLANS  (what the UI shows as pending steps)
# ====================================================================
VECTOR_PLANS = {
    "bm25": [("retrieve", "Keyword search (BM25)"), ("generate", "Generate answer")],
    "fusion": [("variants", "Write query variations"), ("retrieve", "Search each variation"),
               ("fuse", "Fuse rankings (RRF)"), ("generate", "Generate answer")],
    "corrective": [("retrieve", "Retrieve passages"), ("grade", "Grade each passage"),
                   ("rewrite", "Rewrite query and retry"), ("generate", "Generate answer")],
    "self": [("decide", "Decide if documents are needed"), ("retrieve", "Retrieve passages"),
             ("grade", "Check passage relevance"), ("generate", "Generate answer"),
             ("verify", "Check the answer is supported")],
}
GRAPH_PLAN = [("entities", "Find entities in the question"), ("match", "Match entities in the graph"),
              ("traverse", "Follow relations"), ("passages", "Collect source passages"),
              ("generate", "Generate answer")]


# ====================================================================
# EVENT STREAMING HELPERS
# ====================================================================
def plan(emit, track, stages):
    emit({"event": "plan", "track": track,
          "stages": [{"id": i, "label": label} for i, label in stages]})


def skip(emit, track, stage_id, detail=""):
    emit({"event": "stage", "track": track, "stage": stage_id,
          "status": "skipped", "detail": detail, "ms": None})


@contextmanager
def stage(emit, track, stage_id):
    info = {"detail": ""}
    start = time.time()
    emit({"event": "stage", "track": track, "stage": stage_id,
          "status": "running", "detail": "", "ms": None})
    try:
        yield info
    except Exception as e:
        emit({"event": "stage", "track": track, "stage": stage_id, "status": "failed",
              "detail": str(getattr(e, "detail", e))[:200],
              "ms": int((time.time() - start) * 1000)})
        raise
    emit({"event": "stage", "track": track, "stage": stage_id, "status": "done",
          "detail": info["detail"], "ms": int((time.time() - start) * 1000)})


def ndjson_stream(worker):
    """Run worker(emit) in a thread and stream its events as newline-delimited JSON."""
    q = queue.Queue()

    def run():
        try:
            worker(q.put)
        except Exception as e:
            q.put({"event": "error", "track": None, "message": str(getattr(e, "detail", e))})
        finally:
            q.put({"event": "done"})
            q.put(None)

    threading.Thread(target=run, daemon=True).start()

    def gen():
        while True:
            item = q.get()
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


# ====================================================================
# LLM / EMBEDDINGS
# ====================================================================
def available_models():
    return [m for m in MODEL_CATALOG if os.getenv(KEY_ENV[m["provider"]])]


def get_llm(model_id: str):
    if not model_id:
        models = available_models()
        if not models:
            raise HTTPException(500, "No chat model available. Add an API key to .env.")
        model_id = models[0]["id"]
    entry = next((m for m in MODEL_CATALOG if m["id"] == model_id), None)
    if entry is None:
        raise HTTPException(400, f"Unknown model '{model_id}'.")
    key_name = KEY_ENV[entry["provider"]]
    if not os.getenv(key_name):
        raise HTTPException(500, f"{key_name} not found in .env file.")
    if entry["provider"] == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_id, temperature=0)
    if entry["provider"] == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model_id, temperature=0)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model_id, temperature=0)


def get_embeddings():
    cfg = EMBEDDING_CONFIG[EMBEDDING_PROVIDER]
    if not os.getenv(cfg["key_env"]):
        raise HTTPException(500, f"{cfg['key_env']} not found in .env file (needed for embeddings).")
    if EMBEDDING_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=cfg["model"])
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(model=cfg["model"])


def ask_llm(llm, template: str, **variables) -> str:
    return (ChatPromptTemplate.from_template(template) | llm | StrOutputParser()).invoke(variables).strip()


def parse_json_list(text: str):
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, list) else []
    except Exception:
        return []


# ====================================================================
# OPTION 1 STORAGE: FAISS + BM25
# ====================================================================
def index_exists() -> bool:
    return os.path.exists(os.path.join(FAISS_FOLDER, "index.faiss"))


def check_embedding_provider():
    if os.path.exists(MARKER_FILE):
        with open(MARKER_FILE, encoding="utf-8") as f:
            built_with = f.read().strip()
        if built_with != EMBEDDING_PROVIDER:
            raise HTTPException(
                409,
                f"The Option 1 index was built with '{built_with}' embeddings but EMBEDDING_PROVIDER "
                f"is '{EMBEDDING_PROVIDER}'. Clear the Option 1 index and upload again.")


def load_db():
    if not index_exists():
        raise HTTPException(404, "Option 1 has no indexed documents yet.")
    check_embedding_provider()
    return FAISS.load_local(FAISS_FOLDER, get_embeddings(), allow_dangerous_deserialization=True)


def doc_summary(db) -> dict:
    summary = {}
    for doc in db.docstore._dict.values():
        name = doc.metadata.get("source_label", "Unknown")
        summary[name] = summary.get(name, 0) + 1
    return summary


def save_chunks_to_faiss(chunks):
    embeddings = get_embeddings()
    if index_exists():
        check_embedding_provider()
        db = FAISS.load_local(FAISS_FOLDER, embeddings, allow_dangerous_deserialization=True)
        db.merge_from(FAISS.from_documents(chunks, embeddings))
    else:
        db = FAISS.from_documents(chunks, embeddings)
    db.save_local(FAISS_FOLDER)
    with open(MARKER_FILE, "w", encoding="utf-8") as f:
        f.write(EMBEDDING_PROVIDER)


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


_bm25 = {"key": None, "docs": [], "obj": None}


def bm25_search(db, q, k):
    items = list(db.docstore._dict.items())
    if not items:
        return []
    key = hash(tuple(i for i, _ in items))
    if _bm25["key"] != key:
        docs = [d for _, d in items]
        _bm25.update(key=key, docs=docs, obj=BM25Okapi([tokenize(d.page_content) for d in docs]))
    scores = _bm25["obj"].get_scores(tokenize(q))
    if len(scores) == 0 or max(scores) <= 0:
        return []
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [_bm25["docs"][i] for i in order]


def vec_search(db, q, k):
    return db.similarity_search(q, k=k)


def rrf(rank_lists, k):
    """Reciprocal Rank Fusion over several ranked lists of documents."""
    fused, by_text = defaultdict(float), {}
    for lst in rank_lists:
        for rank, d in enumerate(lst):
            by_text[d.page_content] = d
            fused[d.page_content] += 1 / (60 + rank)
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    return [by_text[t] for t in top]


def hybrid_search(db, q, k):
    return rrf([vec_search(db, q, k * 2), bm25_search(db, q, k * 2)], k)


def to_sources(docs):
    out = []
    for d in docs:
        page = d.metadata.get("page")
        out.append({"source": d.metadata.get("source_label", "Unknown"),
                    "page": page + 1 if isinstance(page, int) else "-",
                    "content": d.page_content})
    return out


def build_context(docs) -> str:
    return "\n\n".join(f"[Source: {s['source']}, page {s['page']}]\n{s['content']}"
                       for s in to_sources(docs))


# ====================================================================
# OPTION 2 STORAGE: NEO4J
# ====================================================================
_driver = None
_schema_ready = False
_neo_status = {"t": 0.0, "ok": False, "msg": "Not checked"}

SCHEMA_QUERIES = [
    "CREATE CONSTRAINT doc_name IF NOT EXISTS FOR (d:Document) REQUIRE d.name IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE",
    "CREATE FULLTEXT INDEX entity_names IF NOT EXISTS FOR (e:Entity) ON EACH [e.name]",
    "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text]",
]

CHUNK_QUERY = """
MERGE (d:Document {name: $doc})
WITH d
UNWIND $rows AS row
MERGE (c:Chunk {id: row.id})
SET c.text = row.text, c.doc = $doc, c.page = row.page
MERGE (d)-[:HAS_CHUNK]->(c)
WITH c, row
UNWIND row.entities AS en
MERGE (e:Entity {key: en.key})
ON CREATE SET e.name = en.name, e.type = en.type
MERGE (c)-[:MENTIONS]->(e)
"""

REL_QUERY = """
UNWIND $rows AS r
MERGE (a:Entity {key: r.s})
ON CREATE SET a.name = r.sn, a.type = 'Concept'
MERGE (b:Entity {key: r.t})
ON CREATE SET b.name = r.tn, b.type = 'Concept'
MERGE (a)-[x:RELATED {rel: r.rel, doc: $doc}]->(b)
"""


def neo4j_configured() -> bool:
    return bool(NEO4J_URI and NEO4J_PASSWORD)


def get_driver():
    global _driver
    if not neo4j_configured():
        raise HTTPException(500, "Neo4j is not configured. Add NEO4J_URI, NEO4J_USERNAME and "
                                 "NEO4J_PASSWORD to the .env file.")
    if _driver is None:
        _driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD),
                                       connection_timeout=5, max_connection_lifetime=200)
    return _driver


def neo_run(query: str, **params):
    with get_driver().session(database=NEO4J_DATABASE) as session:
        return session.run(query, **params).data()


def neo4j_status():
    if not neo4j_configured():
        return False, "Not configured in .env"
    if time.time() - _neo_status["t"] < 30:
        return _neo_status["ok"], _neo_status["msg"]
    try:
        get_driver().verify_connectivity()
        _neo_status.update(t=time.time(), ok=True, msg="Connected")
    except Exception as e:
        _neo_status.update(t=time.time(), ok=False, msg=str(e)[:160])
    return _neo_status["ok"], _neo_status["msg"]


def ensure_graph_schema():
    global _schema_ready
    if _schema_ready:
        return
    for q in SCHEMA_QUERIES:
        neo_run(q)
    neo_run("CALL db.awaitIndexes(60)")
    _schema_ready = True


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def lucene_escape(text: str) -> str:
    return re.sub(r'([+\-&|!(){}\[\]^"~*?:\\/])', r"\\\1", text)


def lucene_query(text: str) -> str:
    tokens = [lucene_escape(w.lower()) for w in re.findall(r"[\w\-.]+", text) if len(w) > 2]   # lower case: Lucene reads AND/OR/NOT as operators
    return " OR ".join(tokens[:12])


def parse_graph_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except Exception:
        data = {}
    ents = [e for e in data.get("entities", []) if isinstance(e, dict) and e.get("name")]
    rels = [r for r in data.get("relations", [])
            if isinstance(r, dict) and r.get("source") and r.get("target") and r.get("relation")]
    return {"entities": ents[:15], "relations": rels[:15]}


def extract_graph(llm, chunks, emit, track):
    """LLM reads chunks in parallel and returns entities and relations per chunk."""
    indexes = list(range(len(chunks)))
    if len(indexes) > GRAPH_MAX_CHUNKS:                      # evenly spaced sample
        step = len(indexes) / GRAPH_MAX_CHUNKS
        indexes = [int(i * step) for i in range(GRAPH_MAX_CHUNKS)]

    def one(i):
        raw = ask_llm(llm, EXTRACT_TEMPLATE, text=chunks[i].page_content[:2500])
        return i, parse_graph_json(raw)

    graphs, done, failed, n_ent, n_rel = {}, 0, 0, 0, 0
    with ThreadPoolExecutor(max_workers=GRAPH_WORKERS) as pool:
        futures = [pool.submit(one, i) for i in indexes]
        for fut in as_completed(futures):
            done += 1
            try:
                i, g = fut.result()
                graphs[i] = g
                n_ent += len(g["entities"])
                n_rel += len(g["relations"])
            except Exception:
                failed += 1
            emit({"event": "stage", "track": track, "stage": "graph_extract", "status": "running",
                  "detail": f"{done}/{len(indexes)} chunks read", "ms": None})
    if not graphs:
        raise RuntimeError("Entity extraction failed for every chunk (check the API key and rate limits).")
    return graphs, n_ent, n_rel, failed


def write_graph(name, chunks, graphs):
    ensure_graph_schema()
    chunk_rows, rel_rows = [], []
    for i, ch in enumerate(chunks):
        g = graphs.get(i, {"entities": [], "relations": []})
        page = ch.metadata.get("page")
        entities = []
        for e in g["entities"]:
            key = norm_key(e["name"])
            if key:
                entities.append({"key": key, "name": str(e["name"]).strip(),
                                 "type": str(e.get("type", "Concept"))[:30]})
        chunk_rows.append({"id": ch.metadata["chunk_id"], "text": ch.page_content,
                           "page": page + 1 if isinstance(page, int) else -1,
                           "entities": entities})
        for r in g["relations"]:
            s, t, rel = norm_key(r["source"]), norm_key(r["target"]), str(r["relation"]).strip()[:60]
            if s and t and rel:
                rel_rows.append({"s": s, "sn": str(r["source"]).strip(),
                                 "t": t, "tn": str(r["target"]).strip(), "rel": rel})
    for start in range(0, len(chunk_rows), 40):
        neo_run(CHUNK_QUERY, doc=name, rows=chunk_rows[start:start + 40])
    for start in range(0, len(rel_rows), 200):
        neo_run(REL_QUERY, doc=name, rows=rel_rows[start:start + 200])


# ====================================================================
# OPTION 1: RAG TYPES
# ====================================================================
def grade(llm, q, docs):
    """Keep only passages the LLM judges relevant."""
    if not docs:
        return []
    numbered = "\n\n".join(f"[{i}] {d.page_content[:600]}" for i, d in enumerate(docs))
    labels = parse_json_list(ask_llm(llm, GRADE_TEMPLATE, q=q, passages=numbered))
    if len(labels) != len(docs):                             # fail open if the reply was unusable or incomplete
        return docs
    return [d for d, lab in zip(docs, labels) if str(lab).lower().startswith("rel")]


def vector_bm25(db, q, k, llm, emit):
    with stage(emit, "vector", "retrieve") as s:
        docs = bm25_search(db, q, k)
        s["detail"] = f"{len(docs)} passages by keyword match"
    return docs, True


def vector_fusion(db, q, k, llm, emit):
    with stage(emit, "vector", "variants") as s:
        text = ask_llm(llm, VARIANTS_TEMPLATE, q=q)
        lines = [re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", ln).strip() for ln in text.splitlines()]
        variants = [q] + [ln for ln in lines if ln][:3]
        s["detail"] = f"{len(variants)} queries"
    with stage(emit, "vector", "retrieve") as s:
        lists = []
        for v in variants:
            lists.append(vec_search(db, v, k * 2))
            lists.append(bm25_search(db, v, k * 2))
        s["detail"] = f"{len(lists)} result lists (vector + keyword)"
    with stage(emit, "vector", "fuse") as s:
        docs = rrf(lists, k)
        s["detail"] = f"top {len(docs)} passages after fusion"
    return docs, True


def vector_corrective(db, q, k, llm, emit):
    with stage(emit, "vector", "retrieve") as s:
        docs = vec_search(db, q, k)
        s["detail"] = f"{len(docs)} passages"
    with stage(emit, "vector", "grade") as s:
        kept = grade(llm, q, docs)
        s["detail"] = f"{len(kept)} of {len(docs)} judged relevant"
    if kept:
        skip(emit, "vector", "rewrite", "not needed, passages were relevant")
        return kept, True
    with stage(emit, "vector", "rewrite") as s:
        new_q = ask_llm(llm, REWRITE_TEMPLATE, q=q)
        kept = grade(llm, new_q, hybrid_search(db, new_q, k * 2))[:k]
        s["detail"] = f"retried with '{new_q[:70]}': {len(kept)} relevant"
    return kept, True


def vector_self(db, q, k, llm, emit):
    with stage(emit, "vector", "decide") as s:
        verdict = ask_llm(llm, DECIDE_TEMPLATE, q=q).upper()
        needed = "NO_RETRIEVE" not in verdict
        s["detail"] = "needs the documents" if needed else "no lookup needed"
    if not needed:
        skip(emit, "vector", "retrieve", "not needed")
        skip(emit, "vector", "grade", "not needed")
        return [], False
    with stage(emit, "vector", "retrieve") as s:
        docs = hybrid_search(db, q, k * 2)
        s["detail"] = f"{len(docs)} passages (vector + keyword)"
    with stage(emit, "vector", "grade") as s:
        kept = grade(llm, q, docs)
        s["detail"] = f"{len(kept)} of {len(docs)} judged relevant"
    return kept[:k], True


VECTOR_FUNCS = {"bm25": vector_bm25, "fusion": vector_fusion,
                "corrective": vector_corrective, "self": vector_self}


def run_vector(req, llm, emit):
    track, k, q, rag = "vector", req.top_k or TOP_K, req.question, req.rag_type
    plan(emit, track, VECTOR_PLANS[rag])
    db = load_db()
    docs, retrieved = VECTOR_FUNCS[rag](db, q, k, llm, emit)

    with stage(emit, track, "generate") as s:
        if not retrieved:
            answer = ask_llm(llm, DIRECT_TEMPLATE, q=q)
            s["detail"] = "answered without documents"
        else:
            context = build_context(docs) if docs else "(no relevant passages were found)"
            answer = ask_llm(llm, ANSWER_TEMPLATE, context=context, question=q)
            s["detail"] = f"used {len(docs)} passages"

    if rag == "self":
        if retrieved and docs:
            with stage(emit, track, "verify") as s:
                context = build_context(docs)
                verdict = ask_llm(llm, VERIFY_TEMPLATE, context=context, answer=answer)
                if verdict.upper().startswith("UNSUPPORTED"):
                    answer = ask_llm(llm, REVISE_TEMPLATE, context=context, question=q,
                                     answer=answer, issue=verdict)
                    s["detail"] = "revised once to remove unsupported claims"
                else:
                    s["detail"] = "answer is supported by the passages"
        else:
            skip(emit, track, "verify", "nothing to verify")

    result = {"answer": answer, "sources": to_sources(docs), "facts": []}
    emit({"event": "answer", "track": track, **result})
    return result


# ====================================================================
# OPTION 2: KNOWLEDGE GRAPH SEARCH
# ====================================================================
def run_graph(req, llm, emit):
    track, k, q = "graph", req.top_k or TOP_K, req.question
    plan(emit, track, GRAPH_PLAN)
    get_driver()
    if not neo_run("MATCH (c:Chunk) RETURN count(c) AS n LIMIT 1")[0]["n"]:
        raise HTTPException(404, "Option 2 graph is empty. Upload a file with 'Build Option 2 graph' ticked.")

    with stage(emit, track, "entities") as s:
        terms = [str(t) for t in parse_json_list(ask_llm(llm, TERMS_TEMPLATE, q=q))][:6]
        if not terms:
            terms = [w for w in re.findall(r"\w+", q) if len(w) > 3][:6]
        s["detail"] = ", ".join(terms)[:150]

    with stage(emit, track, "match") as s:
        matched = {}
        for term in terms:
            lq = lucene_query(term)
            if not lq:
                continue
            rows = neo_run(
                "CALL db.index.fulltext.queryNodes('entity_names', $q) YIELD node, score "
                "RETURN node.key AS key, node.name AS name, score ORDER BY score DESC LIMIT 4", q=lq)
            for r in rows:
                if r["key"] not in matched or r["score"] > matched[r["key"]]["score"]:
                    matched[r["key"]] = r
        top = sorted(matched.values(), key=lambda r: r["score"], reverse=True)[:8]
        primary = [r["key"] for r in top]
        s["detail"] = (", ".join(r["name"] for r in top)[:150]
                       if top else "no entity matched, will use text search")

    with stage(emit, track, "traverse") as s:
        facts, neighbour_keys, seen = [], set(), set()
        if primary:
            rows = neo_run(
                "MATCH (e:Entity)-[r:RELATED]-(n:Entity) WHERE e.key IN $keys "
                "RETURN e.name AS e, n.name AS n, n.key AS nkey, r.rel AS rel, "
                "startNode(r) = e AS outgoing LIMIT 40", keys=primary)
            for r in rows:
                fact = (f"{r['e']} — {r['rel']} → {r['n']}" if r["outgoing"]
                        else f"{r['n']} — {r['rel']} → {r['e']}")
                if fact not in seen:
                    seen.add(fact)
                    facts.append(fact)
                neighbour_keys.add(r["nkey"])
        s["detail"] = f"{len(facts)} relations followed"

    with stage(emit, track, "passages") as s:
        rows = []
        if primary:
            rows = neo_run(
                "MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE e.key IN $all_keys "
                "WITH c, sum(CASE WHEN e.key IN $primary THEN 2 ELSE 1 END) AS score "
                "ORDER BY score DESC LIMIT $k "
                "RETURN c.text AS text, c.doc AS doc, c.page AS page",
                all_keys=list(set(primary) | neighbour_keys), primary=primary, k=k)
            s["detail"] = f"{len(rows)} passages linked to the matched entities"
        if not rows:
            lq = lucene_query(q)
            if lq:
                rows = neo_run(
                    "CALL db.index.fulltext.queryNodes('chunk_text', $q) YIELD node, score "
                    "RETURN node.text AS text, node.doc AS doc, node.page AS page "
                    "ORDER BY score DESC LIMIT $k", q=lq, k=k)
            s["detail"] = f"{len(rows)} passages from full-text fallback"
        sources = [{"source": r["doc"], "page": r["page"] if r["page"] and r["page"] > 0 else "-",
                    "content": r["text"]} for r in rows]

    with stage(emit, track, "generate") as s:
        context = ("\n\n".join(f"[Source: {x['source']}, page {x['page']}]\n{x['content']}"
                               for x in sources) or "(no passages found)")
        facts_text = "\n".join(f"- {f}" for f in facts[:25]) or "(no graph facts found)"
        answer = ask_llm(llm, GRAPH_ANSWER_TEMPLATE, facts=facts_text, context=context, question=q)
        s["detail"] = f"used {len(facts[:25])} facts and {len(sources)} passages"

    result = {"answer": answer, "sources": sources, "facts": facts[:25]}
    emit({"event": "answer", "track": track, **result})
    return result


# ====================================================================
# ENDPOINT: ASK
# ====================================================================
class AskRequest(BaseModel):
    question: str
    option: str = "vector"          # vector | graph | both
    rag_type: str = "corrective"    # self | corrective | fusion | bm25 (Option 1 only)
    model_name: str = ""
    top_k: Optional[int] = None


@app.post("/ask")
def ask(req: AskRequest):
    if req.option not in ("vector", "graph", "both"):
        raise HTTPException(400, "option must be vector, graph or both.")
    if req.option in ("vector", "both") and req.rag_type not in RAG_TYPES:
        raise HTTPException(400, f"rag_type must be one of: {list(RAG_TYPES)}")
    llm = get_llm(req.model_name)

    def work(emit):
        results, tracks = {}, []
        if req.option in ("vector", "both"):
            tracks.append(("vector", run_vector))
        if req.option in ("graph", "both"):
            tracks.append(("graph", run_graph))
        if req.option == "both":
            plan(emit, "merge", [("merge", "Merge both answers")])

        def runner(name, fn):
            try:
                results[name] = fn(req, llm, emit)
            except Exception as e:
                emit({"event": "error", "track": name, "message": str(getattr(e, "detail", e))})

        threads = [threading.Thread(target=runner, args=t) for t in tracks]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        if req.option == "both":
            if len(results) == 2:
                with stage(emit, "merge", "merge") as s:
                    merged = ask_llm(llm, MERGE_TEMPLATE, q=req.question,
                                     a=results["vector"]["answer"], b=results["graph"]["answer"])
                    s["detail"] = "combined both answers"
                emit({"event": "answer", "track": "merge", "answer": merged,
                      "sources": [], "facts": []})
            else:
                skip(emit, "merge", "merge", "one option failed, nothing to merge")

    return ndjson_stream(work)


# ====================================================================
# ENDPOINT: UPLOAD (streams progress for every file)
# ====================================================================
@app.post("/upload")
def upload(files: List[UploadFile] = File(...),
           build_vector: bool = Form(True),
           build_graph: bool = Form(True),
           model_name: str = Form("")):
    payloads = [(f.filename, f.file.read()) for f in files]    # read now, the request closes later
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    def work(emit):
        graph_on = build_graph
        if graph_on and not neo4j_configured():
            emit({"event": "error", "track": None,
                  "message": "Option 2 skipped: Neo4j is not configured in .env."})
            graph_on = False

        vector_existing = set(doc_summary(load_db()).keys()) if (build_vector and index_exists()) else set()
        graph_existing = set()
        if graph_on:
            ensure_graph_schema()
            graph_existing = {r["name"] for r in neo_run("MATCH (d:Document) RETURN d.name AS name")}
        llm = None

        for name, data in payloads:
            ext = os.path.splitext(name)[1].lower()
            stages = [("extract", "Extract text"), ("split", "Clean and split")]
            if build_vector:
                stages.append(("embed", "Embed and save (Option 1)"))
            if graph_on:
                stages += [("graph_extract", "Extract entities (Option 2)"),
                           ("graph_write", "Write to Neo4j (Option 2)")]
            plan(emit, name, stages)

            if ext not in SUPPORTED:
                emit({"event": "error", "track": name, "message": f"Unsupported file type {ext}"})
                continue

            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:   # Windows-safe
                    tmp.write(data)
                    tmp_path = tmp.name

                with stage(emit, name, "extract") as s:
                    docs = get_loader(tmp_path, ext).load()
                    for d in docs:
                        d.page_content = clean_text(d.page_content)
                        d.metadata["source_label"] = name
                    s["detail"] = f"{len(docs)} pages or sections"

                with stage(emit, name, "split") as s:
                    chunks = splitter.split_documents(docs)
                    if not chunks:
                        raise ValueError("No readable text found (is it a scanned or image-only file?).")
                    for i, ch in enumerate(chunks):
                        ch.metadata["chunk_id"] = f"{name}::{i}"
                    s["detail"] = f"{len(chunks)} chunks"

                if build_vector:
                    if name in vector_existing:
                        skip(emit, name, "embed", "already indexed")
                    else:
                        with stage(emit, name, "embed") as s:
                            save_chunks_to_faiss(chunks)
                            vector_existing.add(name)                  # a repeated name in the same batch is now skipped
                            s["detail"] = f"{len(chunks)} vectors saved to FAISS"

                if graph_on:
                    if name in graph_existing:
                        skip(emit, name, "graph_extract", "already in the graph")
                        skip(emit, name, "graph_write", "already in the graph")
                    else:
                        try:
                            if llm is None:
                                llm = get_llm(model_name)
                            with stage(emit, name, "graph_extract") as s:
                                graphs, n_ent, n_rel, failed = extract_graph(llm, chunks, emit, name)
                                s["detail"] = (f"{len(graphs)} chunks read: {n_ent} entities, "
                                               f"{n_rel} relations" + (f" ({failed} failed)" if failed else ""))
                            with stage(emit, name, "graph_write") as s:
                                write_graph(name, chunks, graphs)
                                graph_existing.add(name)
                                s["detail"] = f"{len(chunks)} passages stored"
                        except Exception as e:
                            emit({"event": "error", "track": name,
                                  "message": f"Option 2 failed: {str(getattr(e, 'detail', e))[:200]}"})
            except Exception as e:
                emit({"event": "error", "track": name, "message": str(getattr(e, "detail", e))[:300]})
            finally:
                if tmp_path:
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

    return ndjson_stream(work)


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get_loader(path: str, ext: str):
    if ext == ".pdf":
        return PyPDFLoader(path)
    if ext == ".docx":
        return Docx2txtLoader(path)
    return TextLoader(path, encoding="utf-8")


# ====================================================================
# DOCUMENT MANAGEMENT
# ====================================================================
@app.get("/documents")
def list_documents():
    vector, graph = [], []
    if index_exists():
        vector = [{"name": n, "chunks": c} for n, c in sorted(doc_summary(load_db()).items())]
    ok, _ = neo4j_status()
    if ok:
        graph = neo_run("MATCH (d:Document) OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk) "
                        "RETURN d.name AS name, count(c) AS chunks ORDER BY name")
    return {"vector": vector, "graph": graph}


@app.delete("/documents/{name}")
def delete_document(name: str, store: str = "both"):
    deleted = []
    if store in ("vector", "both") and index_exists():
        db = load_db()
        ids = [i for i, d in db.docstore._dict.items() if d.metadata.get("source_label") == name]
        if ids:
            db.delete(ids)
            if len(db.docstore._dict) == 0:
                shutil.rmtree(FAISS_FOLDER, ignore_errors=True)
            else:
                db.save_local(FAISS_FOLDER)
            deleted.append("vector")
    if store in ("graph", "both") and neo4j_configured():
        neo_run("MATCH (d:Document {name: $name}) OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk) "
                "DETACH DELETE c, d", name=name)
        neo_run("MATCH ()-[r:RELATED {doc: $name}]->() DELETE r", name=name)
        neo_run("MATCH (e:Entity) WHERE NOT (e)--() DELETE e")
        deleted.append("graph")
    return {"deleted_from": deleted, "name": name}


@app.delete("/reset")
def reset(store: str = "both"):
    if store in ("vector", "both"):
        shutil.rmtree(FAISS_FOLDER, ignore_errors=True)
    if store in ("graph", "both") and neo4j_configured():
        neo_run("MATCH (n) WHERE n:Document OR n:Chunk OR n:Entity DETACH DELETE n")
    return {"status": "cleared", "store": store}


@app.get("/status")
def status():
    cfg = EMBEDDING_CONFIG[EMBEDDING_PROVIDER]
    neo_ok, neo_msg = neo4j_status()
    return {
        "embedding_provider": EMBEDDING_PROVIDER,
        "embedding_key_name": cfg["key_env"],
        "embedding_key_loaded": bool(os.getenv(cfg["key_env"])),
        "models": [{"label": m["label"], "id": m["id"]} for m in available_models()],
        "rag_types": [{"id": k, "label": v} for k, v in RAG_TYPES.items()],
        "neo4j_ok": neo_ok,
        "neo4j_msg": neo_msg,
    }