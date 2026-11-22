import json
import time
from urllib.parse import quote

import requests
import streamlit as st

BACKEND_URL = "http://127.0.0.1:8000"
UPLOAD_TYPES = ["pdf", "docx", "txt", "md"]
ICONS = {"pending": "⚪", "running": "⏳", "done": "✅", "failed": "❌", "skipped": "⏭️"}
OPTIONS = {
    "vector": "Option 1 · Vector RAG",
    "graph": "Option 2 · Knowledge graph (Neo4j)",
    "both": "Run both and compare",
}
RAG_HELP = {
    "self": "Self RAG: the model decides if it needs the documents, checks each passage is relevant, "
            "then checks its own answer is supported.",
    "corrective": "Corrective RAG: grades the retrieved passages and, if none are relevant, rewrites "
                  "the query and searches again.",
    "fusion": "Fusion RAG: writes several versions of your question, searches each one, and merges "
              "the rankings.",
    "bm25": "BM25: classic keyword search. Fast, and good when exact words, names or numbers matter.",
}

st.set_page_config(page_title="Dual RAG Analyser", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; max-width: 1250px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#0a1235 0%,#101a4d 60%,#1d1458 100%);}
[data-testid="stSidebar"] * {color: #e9edff;}
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: rgba(255,255,255,.09); border: 1px solid rgba(160,170,255,.35);}
[data-testid="stSidebar"] .stButton > button {border-radius: 10px; font-weight: 600;
    border: 1px solid rgba(160,170,255,.35); background: rgba(255,255,255,.07); color: #fff;}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg,#7b2ff7,#a14df5); border: none;}
.banner {background: linear-gradient(100deg,#1536c9 0%,#5b2bd6 55%,#8a3ff0 100%);
    border-radius: 22px; padding: 1.6rem 2.2rem; color: #fff; margin-bottom: 1rem;}
.banner h1 {color:#fff; font-size: 1.9rem; margin: 0 0 .3rem 0; padding: 0;}
.banner p {color:#e2e6ff; margin: 0;}
</style>
""", unsafe_allow_html=True)

for key, default in {"last_run": None, "last_upload": None, "up_key": 0}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ====================================================================
# HELPERS
# ====================================================================
def error_detail(resp, default="Request failed"):
    try:
        return resp.json().get("detail", default)
    except Exception:
        return resp.text[:200] or default


def stream_events(path, **kwargs):
    """POST to the backend and yield each streamed JSON event."""
    with requests.post(f"{BACKEND_URL}{path}", stream=True, **kwargs) as r:
        if r.status_code != 200:
            raise RuntimeError(error_detail(r))
        r.encoding = "utf-8"
        for line in r.iter_lines(decode_unicode=True):
            if line:
                yield json.loads(line)


def draw_tracker(slot, title, plan, states):
    """Draw the stage list with a progress bar into a placeholder."""
    total = len(plan) or 1
    finished = sum(1 for s in plan if states.get(s["id"], {}).get("status") in ("done", "skipped"))
    with slot.container():
        st.markdown(f"**{title}**")
        st.progress(finished / total)
        for s in plan:
            info = states.get(s["id"], {})
            status = info.get("status", "pending")
            ms = f" · {info['ms'] / 1000:.1f}s" if status == "done" and info.get("ms") is not None else ""
            st.markdown(f"{ICONS[status]} **{s['label']}**{ms}")
            if info.get("detail") and status != "pending":
                st.caption(info["detail"])


def draw_result(slot, res):
    with slot.container():
        st.markdown(res.get("answer", ""))
        if res.get("facts"):
            with st.expander(f"🕸 Graph facts ({len(res['facts'])})"):
                for f in res["facts"]:
                    st.markdown(f"- {f}")
        if res.get("sources"):
            with st.expander(f"📚 Sources ({len(res['sources'])})"):
                for i, c in enumerate(res["sources"], 1):
                    st.markdown(f"**{i}. {c['source']}** · page {c['page']}")
                    st.text(c["content"])


# ====================================================================
# LOAD BACKEND INFO
# ====================================================================
status, docs_info, backend_ok, backend_error = {}, {"vector": [], "graph": []}, True, None
try:
    status = requests.get(f"{BACKEND_URL}/status", timeout=8).json()
    r = requests.get(f"{BACKEND_URL}/documents", timeout=20)
    if r.status_code == 200:
        docs_info = r.json()
    else:
        backend_error = error_detail(r)
except requests.exceptions.ConnectionError:
    backend_ok = False
except Exception as e:
    backend_error = str(e)

models = status.get("models", [])
rag_types = status.get("rag_types", [])
rag_labels = {t["id"]: t["label"] for t in rag_types}
neo_ok = status.get("neo4j_ok", False)
vector_docs = {d["name"]: d["chunks"] for d in docs_info.get("vector", [])}
graph_docs = {d["name"]: d["chunks"] for d in docs_info.get("graph", [])}

# ====================================================================
# SIDEBAR
# ====================================================================
with st.sidebar:
    st.markdown("### 🔎 Dual RAG Analyser")
    st.markdown("**🤖 AI model**")
    model_label = st.selectbox("AI model", [m["label"] for m in models],
                               label_visibility="collapsed") if models else None
    model_id = next((m["id"] for m in models if m["label"] == model_label), "")

    st.divider()
    st.markdown("**📤 Upload documents**")
    uploaded = st.file_uploader("Files", type=UPLOAD_TYPES, accept_multiple_files=True,
                                key=f"up_{st.session_state.up_key}", label_visibility="collapsed")
    build_vector = st.checkbox("Build Option 1 index (vector)", value=True)
    build_graph = st.checkbox("Build Option 2 graph (Neo4j)", value=neo_ok, disabled=not neo_ok)
    if not neo_ok and backend_ok:
        st.caption(f"Option 2 unavailable: {status.get('neo4j_msg', 'unknown')}")
    process = st.button("Process files", type="primary",
                        disabled=not uploaded or not backend_ok or not (build_vector or build_graph))

    st.divider()
    with st.expander("📚 Knowledge base"):
        names = sorted(set(vector_docs) | set(graph_docs))
        if not names:
            st.caption("No documents yet.")
        for n in names:
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"📄 {n}")
            c1.caption(f"Option 1: {vector_docs.get(n, '-')} chunks · Option 2: {graph_docs.get(n, '-')} passages")
            if c2.button("🗑️", key=f"del_{n}", help=f"Remove {n} from both options"):
                requests.delete(f"{BACKEND_URL}/documents/{quote(n, safe='')}", params={"store": "both"})
                st.rerun()
        if names:
            b1, b2 = st.columns(2)
            if b1.button("Clear Option 1"):
                requests.delete(f"{BACKEND_URL}/reset", params={"store": "vector"})
                st.rerun()
            if b2.button("Clear Option 2"):
                requests.delete(f"{BACKEND_URL}/reset", params={"store": "graph"})
                st.rerun()

# ====================================================================
# MAIN: BANNER AND STATUS
# ====================================================================
st.markdown('<div class="banner"><h1>Dual RAG Document Analyser</h1>'
            '<p>Upload documents, pick a pipeline, ask a question and watch the data move through each stage.</p>'
            '</div>', unsafe_allow_html=True)

if not backend_ok:
    st.error("Backend offline. Start FastAPI on port 8000.")
elif backend_error:
    st.error(f"Backend error: {backend_error}")
elif not status.get("embedding_key_loaded"):
    st.error(f"{status.get('embedding_key_name')} missing in .env (needed for Option 1 embeddings).")
elif not models:
    st.error("No chat model available. Add OPENAI_API_KEY, ANTHROPIC_API_KEY or GOOGLE_API_KEY to .env.")

upload_area = st.container()

# ====================================================================
# MAIN: CONTROLS
# ====================================================================
option = st.radio("Pipeline", list(OPTIONS), format_func=OPTIONS.get, horizontal=True)
rag_type = None
if option in ("vector", "both"):
    rag_type = st.selectbox("RAG type (Option 1)", [t["id"] for t in rag_types],
                            format_func=lambda x: rag_labels.get(x, x))
    if rag_type:
        st.caption(RAG_HELP.get(rag_type, ""))

problems = []
if option in ("vector", "both") and not vector_docs:
    problems.append("Option 1 has no indexed documents. Upload a file with 'Build Option 1 index' ticked.")
if option in ("graph", "both"):
    if not neo_ok:
        problems.append(f"Option 2 needs Neo4j: {status.get('neo4j_msg', 'unavailable')}")
    elif not graph_docs:
        problems.append("Option 2 graph is empty. Upload a file with 'Build Option 2 graph' ticked.")
for p in problems:
    st.warning(p)

with st.form("ask_form"):
    question = st.text_input("Search key / prompt",
                             placeholder="e.g. What premium does a farmer pay for Kharif crops?")
    submitted = st.form_submit_button("Run ▶", type="primary",
                                      disabled=not backend_ok or not models)

result_area = st.container()


# ====================================================================
# PIPELINE LAYOUT AND PAINTING
# ====================================================================
def make_layout(opt):
    pipes = [p for p in ("vector", "graph") if opt in (p, "both")]
    slots = {}
    for col, p in zip(st.columns(len(pipes)), pipes):
        with col:
            slots[p] = {"tracker": st.empty(), "result": st.empty()}
    if opt == "both":
        slots["merge"] = {"tracker": st.empty(), "result": st.empty()}
    return slots


def paint(slots, titles, run, track):
    if track not in slots:
        return
    draw_tracker(slots[track]["tracker"], titles[track],
                 run["plans"].get(track, []), run["states"].get(track, {}))
    if track in run["errors"]:
        slots[track]["result"].error(run["errors"][track])
    elif track in run["results"]:
        draw_result(slots[track]["result"], run["results"][track])


def run_ask(payload, titles):
    run = {"plans": {}, "states": {}, "results": {}, "errors": {}}
    slots = make_layout(payload["option"])
    started = time.time()
    try:
        for ev in stream_events("/ask", json=payload, timeout=900):
            kind, track = ev["event"], ev.get("track")
            if kind == "plan":
                run["plans"][track] = ev["stages"]
            elif kind == "stage":
                run["states"].setdefault(track, {})[ev["stage"]] = {
                    "status": ev["status"], "detail": ev.get("detail"), "ms": ev.get("ms")}
            elif kind == "answer":
                run["results"][track] = ev
            elif kind == "error":
                if track:
                    run["errors"][track] = ev["message"]
                else:
                    st.error(ev["message"])
            if kind in ("plan", "stage", "answer", "error") and track:
                paint(slots, titles, run, track)
    except Exception as e:
        st.error(f"Request failed: {e}")
        return
    st.caption(f"Finished in {time.time() - started:.1f}s")
    st.session_state.last_run = {"option": payload["option"], "titles": titles,
                                 "question": payload["question"], "run": run}


def replay_run(last):
    st.caption(f"Last question: {last['question']}")
    slots = make_layout(last["option"])
    for track in slots:
        paint(slots, last["titles"], last["run"], track)


# ====================================================================
# UPLOAD RUN (live tracker, then stored for replay)
# ====================================================================
def run_upload():
    files = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in uploaded]
    form = {"build_vector": str(build_vector).lower(), "build_graph": str(build_graph).lower(),
            "model_name": model_id}
    state, slots = {}, {}
    st.subheader("Processing documents")
    try:
        for ev in stream_events("/upload", files=files, data=form, timeout=3600):
            kind, track = ev["event"], ev.get("track")
            if kind == "plan":
                state[track] = {"plan": ev["stages"], "states": {}, "errors": []}
                slots[track] = st.empty()
            elif kind == "stage" and track in state:
                state[track]["states"][ev["stage"]] = {
                    "status": ev["status"], "detail": ev.get("detail"), "ms": ev.get("ms")}
            elif kind == "error":
                if track in state:
                    state[track]["errors"].append(ev["message"])
                else:
                    st.error(ev["message"])
            if track in slots:
                draw_tracker(slots[track], f"📄 {track}", state[track]["plan"], state[track]["states"])
                for msg in state[track]["errors"]:
                    st.error(f"{track}: {msg}")
    except Exception as e:
        st.error(f"Upload failed: {e}")
        return
    st.session_state.last_upload = state
    st.session_state.up_key += 1
    st.rerun()


def replay_upload(state):
    with st.expander("Last upload", expanded=True):
        for name, s in state.items():
            draw_tracker(st.empty(), f"📄 {name}", s["plan"], s["states"])
            for msg in s["errors"]:
                st.error(f"{name}: {msg}")


# ====================================================================
# RUN
# ====================================================================
if process and uploaded:
    with upload_area:
        run_upload()
elif st.session_state.last_upload:
    with upload_area:
        replay_upload(st.session_state.last_upload)

if submitted:
    if not question.strip():
        result_area.warning("Type a question first.")
    elif problems:
        result_area.error("Fix the warnings above before running.")
    else:
        titles = {"vector": f"Option 1 · {rag_labels.get(rag_type, '')}",
                  "graph": "Option 2 · Knowledge graph",
                  "merge": "Merged answer"}
        with result_area:
            run_ask({"question": question.strip(), "option": option,
                     "rag_type": rag_type or "corrective", "model_name": model_id}, titles)
elif st.session_state.last_run:
    with result_area:
        replay_run(st.session_state.last_run)