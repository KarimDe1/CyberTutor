import os
import json
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()

DATA_DIR        = Path("data")
HISTORY_DIR     = Path("chat_history")
FAISS_DIR       = Path("faiss_index")
LOGS_DIR        = Path("logs")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL      = "llama-3.3-70b-versatile"
CHUNK_SIZE      = 900
CHUNK_OVERLAP   = 180
TOP_K           = 5

for d in [HISTORY_DIR, FAISS_DIR, LOGS_DIR]:
    d.mkdir(exist_ok=True)

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="CyberTutor RAG", page_icon="🛡️", layout="wide")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
    background-color: #0d0d0f;
    color: #e8e8f0;
}
.stApp { background-color: #0d0d0f; }
section[data-testid="stSidebar"] {
    background-color: #111114;
    border-right: 1px solid #2a2a32;
}
.chat-user {
    display: flex;
    justify-content: flex-end;
    margin: 12px 0;
}
.chat-bot {
    display: flex;
    justify-content: flex-start;
    margin: 12px 0;
}
.bubble-user {
    background: #1e1b4b;
    border: 1px solid #2d2a6e;
    border-radius: 14px 14px 4px 14px;
    padding: 14px 18px;
    max-width: 70%;
    font-size: 14px;
    line-height: 1.7;
    color: #e8e8f0;
}
.bubble-bot {
    background: #18181c;
    border: 1px solid #2a2a32;
    border-radius: 14px 14px 14px 4px;
    padding: 14px 18px;
    max-width: 75%;
    font-size: 14px;
    line-height: 1.7;
    color: #e8e8f0;
}
.bubble-cours { border-left: 3px solid #7c6af7; }
.bubble-quiz  { border-left: 3px solid #34d399; }
.bubble-scenario { border-left: 3px solid #f87171; }
.mode-badge {
    display: inline-block;
    font-size: 10px;
    font-family: 'JetBrains Mono', monospace;
    padding: 2px 8px;
    border-radius: 20px;
    margin-bottom: 6px;
    font-weight: 600;
    letter-spacing: 0.5px;
}
.badge-cours    { background: rgba(124,106,247,0.2); color: #a78bfa; }
.badge-quiz     { background: rgba(52,211,153,0.2);  color: #34d399; }
.badge-scenario { background: rgba(248,113,113,0.2); color: #f87171; }
.sources-box {
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid #2a2a32;
    font-size: 12px;
    color: #a78bfa;
    font-family: 'JetBrains Mono', monospace;
}
.chunk-box {
    background: #222228;
    border: 1px solid #2a2a32;
    border-radius: 8px;
    padding: 10px 14px;
    margin-top: 6px;
    font-size: 12px;
    color: #9090a8;
}
.chunk-meta {
    color: #a78bfa;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    margin-bottom: 4px;
}
.stat-card {
    background: #18181c;
    border: 1px solid #2a2a32;
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 12px;
    color: #9090a8;
}
.stat-card b { color: #e8e8f0; }
.mode-selector {
    background: #18181c;
    border: 2px solid #2a2a32;
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 8px;
    cursor: pointer;
    transition: all 0.2s;
}
.mode-selector.active { border-color: #7c6af7; }
div[data-testid="stTextInput"] input {
    background: #18181c !important;
    border: 1px solid #2a2a32 !important;
    border-radius: 12px !important;
    color: #e8e8f0 !important;
    font-family: 'Sora', sans-serif !important;
    font-size: 14px !important;
    padding: 12px 16px !important;
}
div[data-testid="stTextInput"] input:focus {
    border-color: #7c6af7 !important;
    box-shadow: 0 0 0 3px rgba(124,106,247,0.15) !important;
}
.stButton button {
    background: #7c6af7 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Sora', sans-serif !important;
    font-size: 13px !important;
    padding: 8px 20px !important;
}
.stButton button:hover { background: #a78bfa !important; }
.status-online {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: #34d399;
}
.dot { width:8px; height:8px; background:#34d399; border-radius:50%; display:inline-block; }
</style>
""", unsafe_allow_html=True)


# ── Prompt Templates ──────────────────────────────────────────────────────────
PROMPTS = {
    "cours": PromptTemplate.from_template("""
You are CyberTutor, an expert cybersecurity instructor specialized in Security+, CEH, Linux+, and CCNA Security certifications.
Answer ONLY using the provided context. If the answer is not in the context, say clearly: "I cannot find this information in the provided documents."

Format your answer with these exact sections:
**Definition:** A clear 2-3 sentence definition.
**How it works:** Step-by-step technical explanation.
**Exam tip:** One key point to remember for certification exams.
**Sources:** List the source files used.

Context:
{context}

Question: {question}
"""),

    "quiz": PromptTemplate.from_template("""
You are CyberTutor, a cybersecurity quiz generator for certification exams (Security+, CEH, Linux+, CCNA).
Generate a multiple choice question based ONLY on the provided context.
If the context doesn't contain enough information, say: "Not enough context to generate a quiz on this topic."

Format your answer EXACTLY like this:
**Question:** [your question here]

A) [option]
B) [option]
C) [option]
D) [option]

**Correct answer:** [letter]
**Explanation:** [why this answer is correct, based on the documents]
**Sources:** [source files]

Context:
{context}

Topic for quiz: {question}
"""),

    "scenario": PromptTemplate.from_template("""
You are CyberTutor, a cybersecurity analyst and instructor specialized in attack/defense scenarios.
Analyze the following scenario using ONLY the provided context.
If the information is not in the context, say: "I cannot find this information in the provided documents."

Format your answer with these exact sections:
**Attack Type:** Name and classification of the attack.
**Technical Mechanism:** How the attack works technically.
**Impact:** What damage it can cause.
**Counter-measures:** At least 3 specific defenses to apply.
**Sources:** List the source files used.

Context:
{context}

Scenario: {question}
"""),
}

MODE_INFO = {
    "cours":    {"icon": "📘", "label": "Course Mode",   "color": "badge-cours",    "desc": "Structured explanation with definition, how it works, and exam tip"},
    "quiz":     {"icon": "❓", "label": "Quiz Mode",     "color": "badge-quiz",     "desc": "Generates a 4-option MCQ with correct answer and explanation"},
    "scenario": {"icon": "⚔️", "label": "Scenario Mode", "color": "badge-scenario", "desc": "Attack/defense analysis with type, mechanism, and counter-measures"},
}


# ── RAG functions ─────────────────────────────────────────────────────────────
def detect_cert(filename: str) -> str:
    fn = filename.lower()
    if "security" in fn:    return "Security+"
    if "ceh" in fn:         return "CEH"
    if "linux" in fn:       return "Linux+"
    if "ccna" in fn:        return "CCNA"
    return "General"


def load_pdf_documents(data_dir: Path):
    pdf_paths = sorted(data_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError("No PDF found in the 'data' folder.")
    documents = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        cert = detect_cert(pdf_path.name)
        for page in pages:
            page.metadata["source"] = pdf_path.name
            page.metadata["certification"] = cert
        documents.extend(pages)
    return documents, [p.name for p in pdf_paths]


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def create_or_load_vectorstore(chunks=None):
    """Load FAISS from disk if it exists, otherwise build and save it."""
    embeddings = get_embeddings()
    index_path = str(FAISS_DIR)

    if (FAISS_DIR / "index.faiss").exists():
        vs = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
        return vs, "loaded"
    else:
        if not chunks:
            raise ValueError("No FAISS index found and no chunks provided to build one.")
        vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(index_path)
        return vs, "built"


def format_context(docs):
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", "?")
        cert   = doc.metadata.get("certification", "")
        if isinstance(page, int):
            page += 1
        parts.append(f"[Extract {i} | source={source} | page={page} | cert={cert}]\n{doc.page_content}")
    return "\n\n".join(parts)


def format_sources(docs):
    unique = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", "?")
        if isinstance(page, int):
            page += 1
        item = f"{source} (page {page})"
        if item not in unique:
            unique.append(item)
    return ", ".join(unique)


def get_chunks_info(docs):
    info = []
    for d in docs:
        page = d.metadata.get("page", "?")
        if isinstance(page, int):
            page += 1
        info.append({
            "source": d.metadata.get("source", "?"),
            "page": page,
            "cert": d.metadata.get("certification", ""),
            "preview": d.page_content[:200].replace("\n", " ")
        })
    return info


# ── Chat history helpers ──────────────────────────────────────────────────────
def save_chat(session_id, title, messages, started_at):
    path = HISTORY_DIR / f"{session_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "id": session_id, "title": title,
            "started_at": started_at,
            "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "messages": messages
        }, f, ensure_ascii=False, indent=2)


def load_chat(session_id):
    path = HISTORY_DIR / f"{session_id}.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def list_saved_chats():
    files = sorted(HISTORY_DIR.glob("*.json"), key=os.path.getmtime, reverse=True)
    chats = []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
                chats.append({
                    "id": data.get("id"),
                    "title": data.get("title", "Untitled"),
                    "saved_at": data.get("saved_at", ""),
                    "msg_count": len([m for m in data.get("messages", []) if m["role"] == "user"])
                })
        except:
            pass
    return chats


def export_session_json(messages, title, session_id, started_at):
    """Export full session to logs/ as JSON (required by cahier des charges)."""
    log_path = LOGS_DIR / f"session_{session_id}.json"
    exchanges = []
    for m in messages:
        if m["role"] == "user":
            exchanges.append({
                "timestamp": m.get("time", ""),
                "mode": m.get("mode", "cours"),
                "question": m["content"],
                "answer": ""
            })
        elif m["role"] == "assistant" and exchanges:
            exchanges[-1]["answer"] = m["content"]

    data = {
        "session_id": session_id,
        "title": title,
        "started_at": started_at,
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_questions": len(exchanges),
        "exchanges": exchanges
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return str(log_path), json.dumps(data, ensure_ascii=False, indent=2)


def export_chat_txt(messages, title):
    lines = [f"CyberTutor RAG — {title}", "=" * 50, ""]
    for m in messages:
        role = "You" if m["role"] == "user" else "CyberTutor"
        mode = f" [{m.get('mode','').upper()}]" if m.get("mode") else ""
        time_str = f" ({m.get('time','')})" if m.get("time") else ""
        lines.append(f"[{role}{mode}{time_str}]")
        lines.append(m["content"])
        lines.append("")
    return "\n".join(lines)


def generate_title(first_question):
    q = first_question.strip()
    return q[:40] + "..." if len(q) > 40 else q


# ── Load RAG (cached) ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_rag():
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise EnvironmentError("GROQ_API_KEY missing. Add it to your .env file.")

    documents, pdf_names = load_pdf_documents(DATA_DIR)
    chunks = split_documents(documents)
    vectorstore, index_status = create_or_load_vectorstore(chunks)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=groq_api_key)
    return retriever, llm, len(documents), len(chunks), pdf_names, index_status


# ── Session state init ────────────────────────────────────────────────────────
defaults = {
    "messages": [],
    "session_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
    "started_at": time.time(),
    "started_at_str": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "chat_title": "New conversation",
    "viewing_history": False,
    "active_mode": "cours",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Load RAG ──────────────────────────────────────────────────────────────────
with st.spinner("🛡️ Loading CyberTutor RAG..."):
    try:
        retriever, llm, n_pages, n_chunks, pdf_names, index_status = load_rag()
    except Exception as e:
        st.error(f"❌ Error: {e}")
        st.stop()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ CyberTutor RAG")
    st.markdown('<div class="status-online"><span class="dot"></span> System online</div>', unsafe_allow_html=True)
    st.markdown("---")

    # Stats
    elapsed = int(time.time() - st.session_state.started_at)
    mins, secs = divmod(elapsed, 60)
    msg_count = len([m for m in st.session_state.messages if m["role"] == "user"])

    st.markdown(f"""
    <div class="stat-card">⏱️ Session time: <b>{mins:02d}:{secs:02d}</b></div>
    <div class="stat-card">💬 Questions asked: <b>{msg_count}</b></div>
    <div class="stat-card">📄 Pages indexed: <b>{n_pages}</b></div>
    <div class="stat-card">🧩 Chunks: <b>{n_chunks}</b></div>
    <div class="stat-card">💾 FAISS index: <b>{index_status}</b></div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Mode selector
    st.markdown("**🎯 Active Mode**")
    for mode_key, info in MODE_INFO.items():
        is_active = st.session_state.active_mode == mode_key
        btn_label = f"{info['icon']} {info['label']} {'✓' if is_active else ''}"
        if st.button(btn_label, key=f"mode_{mode_key}"):
            st.session_state.active_mode = mode_key
            st.rerun()

    st.markdown("---")

    # PDFs
    st.markdown("**📂 Loaded PDFs**")
    for name in pdf_names:
        st.markdown(f"- `{name}`")

    st.markdown("---")

    # Actions
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✏️ New chat"):
            if st.session_state.messages:
                save_chat(st.session_state.session_id, st.session_state.chat_title,
                          st.session_state.messages, st.session_state.started_at_str)
            st.session_state.messages = []
            st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.session_state.started_at = time.time()
            st.session_state.started_at_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.chat_title = "New conversation"
            st.session_state.viewing_history = False
            st.rerun()
    with col2:
        if st.button("🗑️ Clear"):
            st.session_state.messages = []
            st.session_state.chat_title = "New conversation"
            st.rerun()

    # Export buttons
    if st.session_state.messages:
        st.markdown("**⬇️ Export**")
        col_a, col_b = st.columns(2)
        with col_a:
            txt = export_chat_txt(st.session_state.messages, st.session_state.chat_title)
            st.download_button("📄 .txt", data=txt,
                file_name=f"chat_{st.session_state.session_id}.txt",
                mime="text/plain", use_container_width=True)
        with col_b:
            _, json_data = export_session_json(
                st.session_state.messages, st.session_state.chat_title,
                st.session_state.session_id, st.session_state.started_at_str)
            st.download_button("📋 .json", data=json_data,
                file_name=f"session_{st.session_state.session_id}.json",
                mime="application/json", use_container_width=True)

    st.markdown("---")

    # Recent chats
    st.markdown("**🕘 Recent chats**")
    saved_chats = list_saved_chats()
    if not saved_chats:
        st.markdown('<span style="color:#5a5a72;font-size:12px;">No saved chats yet</span>', unsafe_allow_html=True)
    else:
        for chat in saved_chats[:8]:
            col_chat, col_del = st.columns([5, 1])
            with col_chat:
                if st.button(f"💬 {chat['title']} ({chat['msg_count']}q)", key=f"hist_{chat['id']}"):
                    loaded = load_chat(chat["id"])
                    if loaded:
                        st.session_state.messages = loaded["messages"]
                        st.session_state.chat_title = loaded["title"]
                        st.session_state.session_id = loaded["id"]
                        st.session_state.started_at_str = loaded.get("started_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                        st.session_state.viewing_history = True
                        st.rerun()
            with col_del:
                if st.button("🗑", key=f"del_{chat['id']}"):
                    path = HISTORY_DIR / f"{chat['id']}.json"
                    if path.exists():
                        path.unlink()
                    st.rerun()


# ── Main area ─────────────────────────────────────────────────────────────────
active_mode = st.session_state.active_mode
mode_info   = MODE_INFO[active_mode]

# Header with active mode badge
st.markdown(
    f"### 🛡️ {st.session_state.chat_title} &nbsp;"
    f'<span class="mode-badge {mode_info["color"]}">{mode_info["icon"]} {mode_info["label"]}</span>',
    unsafe_allow_html=True
)
st.caption(mode_info["desc"])

if st.session_state.viewing_history:
    st.info("📖 Continuing saved chat — you can keep asking questions below.")

# ── Display messages ──────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    msg_time = msg.get("time", "")
    msg_mode = msg.get("mode", "cours")
    time_html = f'<div style="font-size:10px;color:#5a5a72;margin-top:4px;">{msg_time}</div>' if msg_time else ""

    if msg["role"] == "user":
        m_info = MODE_INFO.get(msg_mode, MODE_INFO["cours"])
        badge  = f'<span class="mode-badge {m_info["color"]}">{m_info["icon"]} {m_info["label"]}</span>'
        st.markdown(
            f'<div class="chat-user"><div>'
            f'{badge}<br>'
            f'<div class="bubble-user">👤 {msg["content"]}</div>'
            f'<div style="font-size:10px;color:#5a5a72;margin-top:4px;text-align:right;">{msg_time}</div>'
            f'</div></div>',
            unsafe_allow_html=True
        )
    else:
        answer = msg["content"]
        chunks = msg.get("chunks", [])
        msg_mode = msg.get("mode", "cours")

        main_text    = answer
        sources_text = ""
        idx = answer.find("\n\nSources:")
        if idx != -1:
            main_text    = answer[:idx]
            sources_text = answer[idx + 2:]

        chunks_html = "".join([
            f'<div class="chunk-box">'
            f'<div class="chunk-meta">📄 {c["source"]} · page {c["page"]} · {c.get("cert","")}</div>'
            f'<div>{c["preview"]}...</div></div>'
            for c in chunks
        ])
        sources_block = f'<div class="sources-box">{sources_text}</div>' if sources_text else ""
        chunks_block  = (
            f'<details><summary style="color:#a78bfa;font-size:12px;cursor:pointer;margin-top:10px;">'
            f'▸ View retrieved chunks ({len(chunks)})</summary>{chunks_html}</details>'
        ) if chunks else ""

        bubble_class = {
            "cours": "bubble-cours", "quiz": "bubble-quiz", "scenario": "bubble-scenario"
        }.get(msg_mode, "")

        st.markdown(
            f'<div class="chat-bot"><div>'
            f'<div class="bubble-bot {bubble_class}">🛡️ '
            f'{main_text.replace(chr(10), "<br>")}'
            f'{sources_block}{chunks_block}</div>'
            f'{time_html}</div></div>',
            unsafe_allow_html=True
        )

# ── Welcome screen ────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**💡 Try asking:**")
    suggestions = {
        "cours":    ["What is AES encryption?", "What is a SQL injection?", "Explain HTTPS protocol"],
        "quiz":     ["Quiz on encryption protocols", "Quiz on network attacks", "Quiz on firewall types"],
        "scenario": ["My server receives 50k SYN packets per second", "ARP poisoning detected on LAN", "Brute force SSH detected"],
    }
    cols = st.columns(3)
    for i, s in enumerate(suggestions.get(active_mode, [])):
        if cols[i].button(s, key=f"sug_{i}"):
            st.session_state.pending_question = s
            st.rerun()

# ── Handle suggestion click ───────────────────────────────────────────────────
if "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")
    mode     = st.session_state.active_mode
    if st.session_state.chat_title == "New conversation":
        st.session_state.chat_title = generate_title(question)

    st.session_state.messages.append({
        "role": "user", "content": question,
        "mode": mode, "time": datetime.now().strftime("%H:%M")
    })

    docs          = retriever.invoke(question)
    context       = format_context(docs)
    sources       = format_sources(docs)
    final_prompt  = PROMPTS[mode].format(context=context, question=question)
    response      = llm.invoke(final_prompt).content
    if "Sources:" not in response:
        response = response.strip() + f"\n\nSources: {sources}"

    st.session_state.messages.append({
        "role": "assistant", "content": response,
        "chunks": get_chunks_info(docs),
        "mode": mode, "time": datetime.now().strftime("%H:%M")
    })
    save_chat(st.session_state.session_id, st.session_state.chat_title,
              st.session_state.messages, st.session_state.started_at_str)
    st.rerun()

# ── Input ─────────────────────────────────────────────────────────────────────
with st.form(key="chat_form", clear_on_submit=True):
    col1, col2 = st.columns([6, 1])
    with col1:
        placeholder_text = {
            "cours":    "Ask a cybersecurity concept to explain...",
            "quiz":     "Enter a topic to generate a quiz question...",
            "scenario": "Describe an attack scenario to analyze...",
        }.get(active_mode, "Ask a question...")
        user_input = st.text_input("", placeholder=placeholder_text, label_visibility="collapsed")
    with col2:
        submitted = st.form_submit_button("Send ➤")

if submitted and user_input.strip():
    question = user_input.strip()
    mode     = st.session_state.active_mode

    if st.session_state.chat_title == "New conversation":
        st.session_state.chat_title = generate_title(question)

    now = datetime.now().strftime("%H:%M")
    st.session_state.messages.append({
        "role": "user", "content": question,
        "mode": mode, "time": now
    })

    docs         = retriever.invoke(question)
    context      = format_context(docs)
    sources      = format_sources(docs)
    final_prompt = PROMPTS[mode].format(context=context, question=question)

    # Streaming
    placeholder   = st.empty()
    full_response = ""
    try:
        for chunk in llm.stream(final_prompt):
            full_response += chunk.content
            placeholder.markdown(
                f'<div class="chat-bot"><div class="bubble-bot">🛡️ '
                f'{full_response.replace(chr(10), "<br>")}▌</div></div>',
                unsafe_allow_html=True
            )
        placeholder.empty()
    except Exception:
        full_response = llm.invoke(final_prompt).content

    if "Sources:" not in full_response:
        full_response = full_response.strip() + f"\n\nSources: {sources}"

    st.session_state.messages.append({
        "role": "assistant", "content": full_response,
        "chunks": get_chunks_info(docs),
        "mode": mode, "time": datetime.now().strftime("%H:%M")
    })

    save_chat(st.session_state.session_id, st.session_state.chat_title,
              st.session_state.messages, st.session_state.started_at_str)
    st.rerun()