import requests
import streamlit as st

API = "http://127.0.0.1:8000"
NOT_FOUND = "I couldn't find this in the document."

st.set_page_config(page_title="DocQA Studio", page_icon="📄", layout="wide")

st.markdown("""
<style>
  .stApp { background-color: #0B0F17; color: #E5E7EB; font-family: sans-serif; }
  section[data-testid="stSidebar"] { background-color: #131A26; }
  .answer-card {
    background-color: #131A26;
    border: 1px solid #243044;
    border-left: 4px solid #3B82F6;
    border-radius: 10px;
    padding: 16px 18px;
    margin-top: 10px;
  }
  .abstain-card {
    background-color: #131A26;
    border: 1px solid #4B382A;
    border-left: 4px solid #F59E0B;
    border-radius: 10px;
    padding: 16px 18px;
    margin-top: 10px;
  }
  .source-pill {
    display: inline-block;
    background-color: #1B2536;
    border: 1px solid #2E3D56;
    border-radius: 6px;
    padding: 4px 10px;
    margin: 4px 6px 0 0;
    font-size: 0.85rem;
    color: #93C5FD;
  }
</style>
""", unsafe_allow_html=True)

st.title("Document Intelligence & Q&A")
st.caption("Grounded answers with page/source citations and threshold abstention")

with st.sidebar:
    st.subheader("Corpus & Scope")
    try:
        health = requests.get(f"{API}/health", timeout=2)
        st.success("API Online (127.0.0.1:8000)" if health.ok else "API Degraded")
    except Exception:
        st.error("API Offline — start uvicorn on port 8000")

    uploaded = st.file_uploader("Upload document", type=["pdf", "txt", "md", "csv"])
    if uploaded and st.button("Index Document", type="primary"):
        with st.spinner("Indexing and embedding..."):
            res = requests.post(
                f"{API}/upload",
                files={"file": (uploaded.name, uploaded.getvalue())},
                timeout=60,
            )
        if res.ok:
            payload = res.json()
            st.session_state["doc_id"] = payload.get("doc_id")
            st.success(f"Indexed `{uploaded.name}` ({payload.get('chunks_added', 0)} chunks)")
        else:
            st.error(f"Upload failed ({res.status_code}): {res.text}")

    scope_all = st.checkbox("Search across all indexed documents", value=True)
    doc_id = None if scope_all else st.text_input("Scoped doc_id", value=st.session_state.get("doc_id", ""))
    show_raw_json = st.checkbox("Include raw JSON inside inspector", value=False)

question = st.text_area("Ask a question about your indexed documents", height=90, placeholder="e.g., How do I reset a forgotten PIN?")
if st.button("Ask Question", type="primary") and question.strip():
    with st.spinner("Retrieving context and generating answer..."):
        try:
            res = requests.post(
                f"{API}/ask",
                json={"question": question.strip(), "doc_id": doc_id or None},
                timeout=120,
            )
            if res.ok:
                data = res.json()
                ans_text = data.get("answer", "")
                sources = data.get("sources", [])
                is_abstain = (NOT_FOUND.lower() in ans_text.lower()) or (len(sources) == 0)

                if is_abstain:
                    st.markdown(
                        f"<div class='abstain-card'><strong>Not found in indexed context:</strong> {ans_text}</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(f"<div class='answer-card'>{ans_text}</div>", unsafe_allow_html=True)
                    st.markdown("**Citations:**")
                    pills = "".join(
                        f"<span class='source-pill'>{s.get('source')} · p.{s.get('page')} · score {s.get('score')}</span>"
                        for s in sources
                    )
                    st.markdown(pills, unsafe_allow_html=True)

                with st.expander("Inspect retrieved chunks"):
                    if not sources:
                        st.write("No chunks met the similarity threshold.")
                    else:
                        for idx, s in enumerate(sources, 1):
                            st.markdown(f"**Chunk {idx}** — `{s.get('source')}` (Page `{s.get('page')}`, Score `{s.get('score')}`)")
                            if s.get("text"):
                                st.write(s["text"])
                    if show_raw_json:
                        st.json(data)
            else:
                st.error(f"Request error ({res.status_code}): {res.text}")
        except Exception as exc:
            st.error(f"Could not reach API: {exc}")
