import os, re, json, time, hashlib
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from pypdf import PdfReader
from docx import Document
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data" / "sample_docs"
UPLOAD_DIR = APP_DIR / "data" / "uploaded_docs"
LOG_PATH = APP_DIR / "data" / "query_logs.jsonl"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Enterprise LMS Knowledge Assistant", page_icon="🎓", layout="wide")

# ------------------------- Utilities -------------------------
def stable_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text

def infer_metadata(text: str, filename: str) -> Dict[str, str]:
    meta = {"source": filename, "department": "General", "role": "Employee", "course_id": "N/A", "title": filename}
    patterns = {
        "title": r"Title:\s*([^\n]+)",
        "department": r"Department:\s*([^\n]+)",
        "role": r"Role:\s*([^\n]+)",
        "course_id": r"Course ID:\s*([^\n]+)|Path ID:\s*([^\n]+)|Policy ID:\s*([^\n]+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text, re.I)
        if m:
            value = next((g for g in m.groups() if g), m.group(1))
            meta[key] = value.strip()
    return meta

def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if path.suffix.lower() == ".docx":
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    return path.read_text(errors="ignore")

def chunk_text(text: str, max_words: int = 140, overlap: int = 30) -> List[str]:
    words = clean_text(text).split()
    if not words:
        return []
    chunks = []
    step = max_words - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + max_words])
        if len(chunk.split()) > 20:
            chunks.append(chunk)
    return chunks

@st.cache_data(show_spinner=False)
def build_index() -> Dict[str, Any]:
    files = list(DATA_DIR.glob("*.txt")) + list(UPLOAD_DIR.glob("*.txt")) + list(UPLOAD_DIR.glob("*.pdf")) + list(UPLOAD_DIR.glob("*.docx"))
    rows = []
    for path in files:
        raw = read_file(path)
        meta = infer_metadata(raw, path.name)
        for idx, chunk in enumerate(chunk_text(raw)):
            rows.append({
                "chunk_id": stable_id(f"{path.name}-{idx}-{chunk}"),
                "text": chunk,
                "chunk_no": idx + 1,
                **meta,
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return {"df": df, "tfidf": None, "matrix": None, "bm25": None}
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000)
    matrix = tfidf.fit_transform(df["text"].tolist())
    tokens = [re.findall(r"\w+", t.lower()) for t in df["text"].tolist()]
    bm25 = BM25Okapi(tokens)
    return {"df": df, "tfidf": tfidf, "matrix": matrix, "bm25": bm25}

def hybrid_search(query: str, role="All", department="All", top_k=5) -> pd.DataFrame:
    index = build_index()
    df, tfidf, matrix, bm25 = index["df"], index["tfidf"], index["matrix"], index["bm25"]
    if df.empty:
        return df
    mask = pd.Series([True] * len(df))
    if department != "All":
        mask &= df["department"].str.contains(department, case=False, na=False)
    if role != "All":
        mask &= df["role"].str.contains(role, case=False, na=False)
    candidates = df[mask].copy()
    if candidates.empty:
        candidates = df.copy()

    q_vec = tfidf.transform([query])
    tfidf_scores = cosine_similarity(q_vec, matrix[candidates.index]).flatten()
    tokenized_query = re.findall(r"\w+", query.lower())
    bm25_all = np.array(bm25.get_scores(tokenized_query))[candidates.index]
    bm25_scores = bm25_all / (bm25_all.max() + 1e-9)
    hybrid = 0.65 * tfidf_scores + 0.35 * bm25_scores
    candidates["score"] = hybrid
    return candidates.sort_values("score", ascending=False).head(top_k)

def create_prompt(query: str, docs: pd.DataFrame) -> str:
    context = "\n\n".join([f"SOURCE {i+1}: {r['title']} | {r['source']} | Chunk {r['chunk_no']}\n{r['text']}" for i, r in docs.iterrows()])
    return f"""You are an Enterprise LMS Knowledge Assistant. Answer only using the context.
If the answer is not found, say you could not find it in the LMS knowledge base.
Include concise citations like [Source 1].

Question: {query}

Context:
{context}

Answer:"""

def llm_answer(query: str, docs: pd.DataFrame, model: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY") or st.session_state.get("openai_key", "")
    prompt = create_prompt(query, docs)
    if OpenAI and api_key:
        try:
            client = OpenAI(api_key=api_key)
            res = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500,
            )
            return res.choices[0].message.content
        except Exception as e:
            return f"LLM call failed, so here is a grounded extractive answer. Error: {e}\n\n" + extractive_answer(query, docs)
    return extractive_answer(query, docs)

def extractive_answer(query: str, docs: pd.DataFrame) -> str:
    if docs.empty or docs["score"].max() < 0.03:
        return "I could not find a reliable answer in the LMS knowledge base. Try uploading a relevant policy, course document, or FAQ."
    bullets = []
    for n, (_, r) in enumerate(docs.head(3).iterrows(), start=1):
        bullets.append(f"- {r['text'][:420]}... [Source {n}: {r['title']}, chunk {r['chunk_no']}]")
    return "Based on the LMS knowledge base, the most relevant information is:\n" + "\n".join(bullets)

def recommend_courses(goal: str, role: str, department: str) -> pd.DataFrame:
    results = hybrid_search(goal + " learning path course skills training", role=role, department=department, top_k=8)
    course_rows = []
    for _, r in results.iterrows():
        if any(x in r["text"].lower() for x in ["course", "learning path", "training", "recommended"]):
            course_rows.append({"Recommendation": r["title"], "Department": r["department"], "Role Fit": r["role"], "Match Score": round(float(r["score"]), 3), "Reason": r["text"][:180] + "..."})
    return pd.DataFrame(course_rows).drop_duplicates("Recommendation")

def log_query(query, role, department, answer, docs):
    record = {
        "time": datetime.utcnow().isoformat(), "query": query, "role": role, "department": department,
        "top_score": float(docs["score"].max()) if not docs.empty else 0,
        "sources": docs["source"].head(3).tolist() if not docs.empty else [],
        "answer_preview": answer[:250]
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

def load_logs() -> pd.DataFrame:
    if not LOG_PATH.exists(): return pd.DataFrame()
    rows = [json.loads(line) for line in LOG_PATH.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)

# ------------------------- UI -------------------------
st.sidebar.title("🎓 LMS AI Assistant")
page = st.sidebar.radio("Navigation", ["Ask Assistant", "Course Recommender", "Upload Knowledge", "Admin Analytics", "System Design"])
st.sidebar.divider()
role = st.sidebar.selectbox("User Role", ["All", "Employee", "Manager", "Finance Analyst", "HR Executive", "HR Analyst", "Admin"])
department = st.sidebar.selectbox("Department", ["All", "Finance", "Human Resources", "HR", "Legal", "Operations", "All Employees"])
model = st.sidebar.selectbox("LLM Model", ["gpt-4o-mini", "gpt-4o"], index=0)
with st.sidebar.expander("Optional OpenAI API Key"):
    st.session_state["openai_key"] = st.text_input("OPENAI_API_KEY", type="password", value=st.session_state.get("openai_key", ""))

st.title("Enterprise LMS Knowledge Assistant")
st.caption("RAG-powered LMS search, policy Q&A, course discovery, citations, and analytics.")

if page == "Ask Assistant":
    st.subheader("Ask a question from the LMS knowledge base")
    examples = [
        "Which trainings are mandatory for finance employees?",
        "What is the HR analytics learning path?",
        "When should cybersecurity awareness be completed?",
        "What should employees do after a suspected data breach?",
    ]
    query = st.text_input("Question", placeholder=examples[0])
    cols = st.columns(4)
    for i, ex in enumerate(examples):
        if cols[i].button(ex):
            query = ex
    if st.button("Generate Answer", type="primary") and query:
        start = time.time()
        docs = hybrid_search(query, role=role, department=department, top_k=5)
        answer = llm_answer(query, docs, model)
        log_query(query, role, department, answer, docs)
        st.markdown("### Answer")
        st.write(answer)
        st.caption(f"Latency: {time.time()-start:.2f}s | Retrieval confidence: {docs['score'].max():.3f}" if not docs.empty else "No sources found")
        st.markdown("### Retrieved Sources")
        st.dataframe(docs[["title", "source", "department", "role", "chunk_no", "score", "text"]], use_container_width=True)

elif page == "Course Recommender":
    st.subheader("Personalized LMS Course Recommendation")
    goal = st.text_area("Learner goal or skill gap", "I want to become an HR data analyst and build dashboards.")
    if st.button("Recommend Learning Path", type="primary"):
        recs = recommend_courses(goal, role, department)
        if recs.empty:
            st.warning("No strong recommendations found. Try uploading more course catalog documents.")
        else:
            st.dataframe(recs, use_container_width=True)

elif page == "Upload Knowledge":
    st.subheader("Admin Knowledge Upload")
    uploaded = st.file_uploader("Upload TXT, PDF, or DOCX documents", accept_multiple_files=True, type=["txt", "pdf", "docx"])
    if uploaded and st.button("Ingest Documents", type="primary"):
        for f in uploaded:
            out = UPLOAD_DIR / f.name
            out.write_bytes(f.getvalue())
        build_index.clear()
        st.success(f"Ingested {len(uploaded)} document(s). Index refreshed.")
    st.info("Tip: include fields like Title, Department, Role, Course ID in your documents for better metadata filtering.")

elif page == "Admin Analytics":
    st.subheader("RAG Usage & Quality Analytics")
    logs = load_logs()
    index = build_index()
    c1, c2, c3 = st.columns(3)
    c1.metric("Indexed Chunks", len(index["df"]))
    c2.metric("Queries Logged", len(logs))
    c3.metric("Documents", index["df"]["source"].nunique() if not index["df"].empty else 0)
    if not logs.empty:
        logs["time"] = pd.to_datetime(logs["time"])
        st.plotly_chart(px.histogram(logs, x="top_score", nbins=10, title="Retrieval Confidence Distribution"), use_container_width=True)
        st.dataframe(logs.sort_values("time", ascending=False), use_container_width=True)
    else:
        st.info("Ask a few questions first to populate analytics.")

else:
    st.subheader("Production Architecture")
    st.code("""
Streamlit UI
  -> FastAPI Chat API
  -> LangGraph workflow: classify -> rewrite -> retrieve -> rerank -> generate -> validate
  -> Hybrid retriever: vector search + BM25 + metadata filters
  -> PostgreSQL: users, roles, courses, logs, feedback
  -> Qdrant/Pinecone: document chunks and embeddings
  -> Redis: cache, sessions, rate limits
  -> LangSmith/RAGAS: tracing and evaluation
  -> Docker/Kubernetes: production deployment
""", language="text")
    st.markdown("""
**Enterprise upgrade path:** replace the in-memory TF-IDF/BM25 index with Qdrant or Pinecone, add FastAPI services, SSO, RBAC, audit logging, async ingestion workers, Redis caching, and RAGAS evaluation.
""")
