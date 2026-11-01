"""
RAG MVP - Streamlit frontend.

Run with:
    streamlit run streamlit_app.py

Expects the FastAPI backend to be running (default: http://localhost:8000).
"""

import os
import time

import requests
import streamlit as st

API_BASE = os.environ.get("RAG_API_BASE", "http://localhost:8000")

_SESSION = requests.Session()

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄", layout="wide")


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def api_get(path: str):
    return _request_json("get", path, timeout=30)


def api_post(path: str, json=None, files=None):
    return _request_json("post", path, json=json, files=files, timeout=120)


def api_delete(path: str):
    return _request_json("delete", path, timeout=30)


def _request_json(method: str, path: str, timeout: int, json=None, files=None):
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            resp = _SESSION.request(
                method.upper(),
                f"{API_BASE}{path}",
                json=json,
                files=files,
                timeout=timeout,
            )
            resp.raise_for_status()
            if resp.content:
                return resp.json()
            return None
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(0.4 * attempt)
                continue

            detail = ""
            if getattr(exc, "response", None) is not None:
                try:
                    detail = exc.response.json().get("detail", "")
                except Exception:
                    detail = exc.response.text
            if "Connection aborted" in str(exc) or "10054" in str(exc):
                st.error("Backend connection was reset while the page was loading. If uvicorn is reloading, wait a moment and try again.")
            else:
                st.error(f"API error: {exc}. {detail}")
            return None

    if last_error is not None:
        st.error(f"API error: {last_error}")
    return None


def _poll_ingestion_status(document_id: str):
    """Poll the ingestion status endpoint until the task completes or fails.

    Returns the final task dict, or ``None`` on network error.
    """
    placeholder = st.empty()
    while True:
        task = api_get(f"/documents/{document_id}/status")
        if task is None:
            return None

        status = task.get("status")
        if status == "completed":
            placeholder.empty()
            return task
        if status == "failed":
            placeholder.empty()
            return task

        placeholder.info(f"Ingesting document… (status: {status})")
        time.sleep(2)


# ----------------------------------------------------------------------
# Sidebar: status + document management
# ----------------------------------------------------------------------

with st.sidebar:
    st.title("📄 RAG Document Assistant")

    stats = api_get("/stats")
    if stats:
        st.caption(f"Backend: {API_BASE}")
        col1, col2 = st.columns(2)
        col1.metric("Documents", stats["documents_indexed"])
        col2.metric("Chunks", stats["total_chunks"])

        if stats["using_fallback_embedder"]:
            st.warning(
                "Using offline fallback embedder (no access to the real "
                f"'{stats['embedding_model']}' model). Search quality will be limited.",
                icon="⚠️",
            )
        if not stats["llm_configured"]:
            st.info("No GEMINI_API_KEY configured — chat will show retrieved passages instead of generated answers.", icon="ℹ️")

    st.divider()
    st.subheader("Upload a document")
    uploaded_file = st.file_uploader("Document file (PDF, DOCX, TXT, MD)", type=["pdf", "docx", "txt", "md"])
    if uploaded_file is not None:
        if st.button("Upload & Index", type="primary", use_container_width=True):
            with st.spinner("Uploading…"):
                result = api_post(
                    "/documents/upload",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/octet-stream")},
                )
            if result:
                document_id = result["document_id"]
                task = _poll_ingestion_status(document_id)
                if task is not None:
                    if task["status"] == "completed":
                        res = task.get("result") or {}
                        st.success(
                            f"Indexed '{task['filename']}' — "
                            f"{res.get('page_count', '?')} pages, "
                            f"{res.get('chunk_count', '?')} chunks"
                        )
                        st.rerun()
                    else:
                        st.error(f"Ingestion failed: {task.get('error', 'unknown error')}")

    st.divider()
    st.subheader("Indexed documents")
    docs = api_get("/documents") or []
    if not docs:
        st.caption("No documents indexed yet.")
    else:
        for doc in docs:
            with st.container(border=True):
                st.text(f"ID: {doc['document_id'][:8]}...")
                st.caption(f"{doc['chunk_count']} chunks")
                if st.button("Delete", key=f"del_{doc['document_id']}", use_container_width=True):
                    api_delete(f"/documents/{doc['document_id']}")
                    st.rerun()


# ----------------------------------------------------------------------
# Main area: Chat + Search tabs
# ----------------------------------------------------------------------

chat_tab, search_tab = st.tabs(["💬 Chat", "🔍 Search"])

with chat_tab:
    st.subheader("Chat with your documents")

    docs = api_get("/documents") or []
    doc_options = {f"{d['document_id'][:8]}... ({d['chunk_count']} chunks)": d["document_id"] for d in docs}

    selected_labels = st.multiselect(
        "Limit to specific documents (optional — leave empty to search all)",
        options=list(doc_options.keys()),
    )
    selected_doc_ids = [doc_options[label] for label in selected_labels] or None

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("sources"):
                with st.expander("Sources"):
                    for s in turn["sources"]:
                        st.markdown(
                            f"**[{s['index']}] {s.get('source_file', 'unknown')}** "
                            f"(page {s.get('page', '?')}, score {s['score']})"
                        )
                        st.caption(s["text"][:400])

    if question := st.chat_input("Ask a question about your documents..."):
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        history_payload = [
            {"role": t["role"], "content": t["content"]} for t in st.session_state.chat_history[:-1]
        ]

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = api_post(
                    "/chat",
                    json={
                        "question": question,
                        "document_ids": selected_doc_ids,
                        "history": history_payload,
                    },
                )
            if result:
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Sources"):
                        for s in result["sources"]:
                            st.markdown(
                                f"**[{s['index']}] {s.get('source_file', 'unknown')}** "
                                f"(page {s.get('page', '?')}, score {s['score']})"
                            )
                            st.caption(s["text"][:400])

                st.session_state.chat_history.append(
                    {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
                )

    if st.session_state.chat_history:
        if st.button("Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()

with search_tab:
    st.subheader("Semantic search")
    search_query = st.text_input("Search query")
    col1, col2 = st.columns([3, 1])
    with col2:
        top_k = st.number_input("Top K", min_value=1, max_value=20, value=4)

    if st.button("Search", type="primary") and search_query:
        results = api_post("/search", json={"query": search_query, "top_k": top_k})
        if results:
            if not results["results"]:
                st.info("No results found.")
            for hit in results["results"]:
                with st.container(border=True):
                    st.markdown(f"**{hit.get('source_file', 'unknown')}** — page {hit.get('page', '?')} — score `{hit['score']}`")
                    st.write(hit["text"])
