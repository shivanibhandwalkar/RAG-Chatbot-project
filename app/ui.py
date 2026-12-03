import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="DocQA · Assistant",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "history" not in st.session_state:
    st.session_state.history = []
if "active_doc_id" not in st.session_state:
    st.session_state.active_doc_id = None
if "active_doc_name" not in st.session_state:
    st.session_state.active_doc_name = None

with st.sidebar:
    st.subheader("Knowledge Base")
    doc_file = st.file_uploader(
        "Upload a file (.pdf, .txt, .md)",
        type=["pdf", "txt", "md"],
    )

    if doc_file is not None and st.button("Upload & Index", use_container_width=True, type="primary"):
        with st.spinner("Indexing document..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/upload",
                    files={"file": (doc_file.name, doc_file.getvalue())},
                    timeout=120,
                )
                if resp.ok:
                    payload = resp.json()
                    st.session_state.active_doc_id = payload.get("doc_id")
                    st.session_state.active_doc_name = doc_file.name
                    st.success(f"Indexed {payload.get('chunks_added', 0)} chunks")
                else:
                    st.error(f"Upload failed ({resp.status_code}): {resp.text}")
            except requests.RequestException as exc:
                st.error(f"Backend unreachable: {exc}")

    if st.session_state.active_doc_id:
        st.info(f"Scoped to: {st.session_state.active_doc_name}")
        if st.button("Query All Documents", use_container_width=True):
            st.session_state.active_doc_id = None
            st.session_state.active_doc_name = None
            st.rerun()
    else:
        st.caption("Scope: All indexed documents")

    st.divider()
    if st.button("New Session", use_container_width=True):
        st.session_state.history = []
        st.rerun()

st.header("Document Q&A Chat")
st.caption("Ask questions grounded in your uploaded documents")

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.write(turn["text"])
        for src in turn.get("sources", []):
            st.caption(f"Source: {src.get('source')} | Page {src.get('page')} | Score {src.get('score')}")

user_prompt = st.chat_input("Ask anything about your indexed files...")

if user_prompt:
    st.session_state.history.append({"role": "user", "text": user_prompt, "sources": []})
    with st.chat_message("user"):
        st.write(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/ask",
                    json={"question": user_prompt, "doc_id": st.session_state.active_doc_id},
                    timeout=120,
                )
                if resp.ok:
                    data = resp.json()
                    reply_text = data.get("answer", "")
                    sources = data.get("sources", [])
                    st.write(reply_text)
                    for src in sources:
                        st.caption(
                            f"Source: {src.get('source')} | Page {src.get('page')} | Score {src.get('score')}"
                        )
                    st.session_state.history.append(
                        {"role": "assistant", "text": reply_text, "sources": sources}
                    )
                else:
                    err = f"Error {resp.status_code}: {resp.text}"
                    st.error(err)
                    st.session_state.history.append({"role": "assistant", "text": err, "sources": []})
            except requests.RequestException as exc:
                err = f"Request error: {exc}"
                st.error(err)
                st.session_state.history.append({"role": "assistant", "text": err, "sources": []})