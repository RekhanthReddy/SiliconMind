import streamlit as st
import os
try:
    if "ANTHROPIC_API_KEY" in st.secrets:
        os.environ["ANTHROPIC_API_KEY"] = st.secrets["ANTHROPIC_API_KEY"]
    if "PINECONE_API_KEY" in st.secrets:
        os.environ["PINECONE_API_KEY"] = st.secrets["PINECONE_API_KEY"]
    if "PINECONE_HOST" in st.secrets:
        os.environ["PINECONE_HOST"] = st.secrets["PINECONE_HOST"]
except Exception:
    pass
    
from src.orchestrator import Orchestrator
from src.ingestion import extract_text, extract_from_url, smart_chunk, index_to_chromadb
from src.retrieval import init_vectorstore, retrieve
from src.pinecone_store import upsert_chunks, search_chunks, get_doc_count
from src.feedback import log_feedback, get_stats
from src.memory import save_message, load_history, get_sessions, delete_session

st.set_page_config(page_title="SiliconMind", page_icon="🔬", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #010409; }
.stApp > header { background-color: #0d1117; border-bottom: 1px solid #21262d; }
section[data-testid="stSidebar"] { background-color: #0d1117 !important; border-right: 1px solid #21262d; }
section[data-testid="stSidebar"] * { color: #c9d1d9 !important; }
section[data-testid="stSidebar"] .stMarkdown h3 { color: #8b949e !important; font-size: 11px !important; text-transform: uppercase; letter-spacing: 0.08em; }
section[data-testid="stSidebar"] hr { border-color: #21262d !important; }
section[data-testid="stSidebar"] .stButton button { background: #161b22; border: 1px solid #30363d; color: #c9d1d9; border-radius: 6px; }
section[data-testid="stSidebar"] .stButton button:hover { background: #21262d; border-color: #8b949e; }
.stChatInput { background: #0d1117 !important; border-top: 1px solid #21262d !important; }
.stChatInput textarea { background: #161b22 !important; border: 1px solid #30363d !important; border-radius: 8px !important; color: #c9d1d9 !important; font-size: 13px !important; }
.stChatInput textarea::placeholder { color: #8b949e !important; }
.stChatInput button { background: #1a7a5e !important; border-radius: 6px !important; }
[data-testid="stChatMessage"] { background: transparent !important; }
[data-testid="stChatMessage"] p { font-size: 13px !important; line-height: 1.6; color: #c9d1d9; }
[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3 { font-size: 13px !important; font-weight: 600 !important; color: #58a6ff !important; margin: 12px 0 4px !important; border-bottom: 1px solid #21262d !important; padding-bottom: 4px !important; }
[data-testid="stChatMessage"] table { width: 100%; border-collapse: collapse; font-size: 12px; margin: 8px 0; }
[data-testid="stChatMessage"] th { background: #161b22; color: #58a6ff; padding: 6px 10px; text-align: left; font-weight: 600; border: 1px solid #30363d; }
[data-testid="stChatMessage"] td { padding: 6px 10px; border: 1px solid #21262d; font-size: 12px; vertical-align: top; color: #c9d1d9; }
[data-testid="stChatMessage"] tr:nth-child(even) td { background: #0d1117; }
[data-testid="stChatMessage"] code { background: #161b22; color: #79c0ff; padding: 1px 5px; border-radius: 4px; font-size: 12px; font-family: monospace; border: 1px solid #30363d; }
[data-testid="stChatMessage"] hr { border: none; border-top: 1px solid #21262d; margin: 10px 0; }
.agent-badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 10px; font-weight: 600; margin-right: 4px; }
.badge-atpg       { background: #2b1e0d; color: #d29922; border: 1px solid #7a4e1a; }
.badge-mbist      { background: #0d2b28; color: #3fb9aa; border: 1px solid #1a6a5e; }
.badge-scan_debug { background: #2b0d0d; color: #f85149; border: 1px solid #7a1a1a; }
.badge-jtag       { background: #0d2b1e; color: #3fb950; border: 1px solid #1a7a5e; }
.badge-research   { background: #1e0d2b; color: #a371f7; border: 1px solid #5a2b8a; }
.badge-general    { background: #0d1e2b; color: #58a6ff; border: 1px solid #1a5090; }
.tool-chip { display: inline-block; background: #161b22; border: 1px solid #30363d; padding: 2px 7px; border-radius: 4px; font-size: 10px; color: #8b949e; margin-right: 4px; }
.conf-high   { background: #0d2b1e; color: #3fb950; padding: 2px 8px; border-radius: 4px; font-size: 11px; border: 1px solid #1a7a5e; }
.conf-medium { background: #2b1e0d; color: #d29922; padding: 2px 8px; border-radius: 4px; font-size: 11px; border: 1px solid #7a4e1a; }
.conf-low    { background: #2b0d0d; color: #f85149; padding: 2px 8px; border-radius: 4px; font-size: 11px; border: 1px solid #7a1a1a; }
.conf-none   { background: #161b22; color: #8b949e; padding: 2px 8px; border-radius: 4px; font-size: 11px; border: 1px solid #30363d; }
.paper-card { background: #0d1117; border-left: 3px solid #1a7a5e; padding: 8px 12px; border-radius: 4px; margin: 4px 0; font-size: 12px; border-top: 1px solid #21262d; border-right: 1px solid #21262d; border-bottom: 1px solid #21262d; }
.paper-card a { color: #58a6ff; font-weight: 600; text-decoration: none; }
.paper-card a:hover { text-decoration: underline; }
.script-box { background: #010409; color: #79c0ff; padding: 14px 16px; border-radius: 6px; font-family: monospace; font-size: 11px; overflow-x: auto; white-space: pre; margin: 8px 0; border: 1px solid #21262d; }
.stMarkdown p { color: #c9d1d9; }
</style>
""", unsafe_allow_html=True)

AGENT_LABELS = {
    "atpg":       ("⚡ ATPG Agent",      "badge-atpg"),
    "mbist":      ("🧠 MBIST Agent",      "badge-mbist"),
    "scan_debug": ("🔍 Scan Debug Agent", "badge-scan_debug"),
    "jtag":       ("🔌 JTAG Agent",       "badge-jtag"),
    "research":   ("📰 Research Agent",   "badge-research"),
    "general":    ("🔬 SiliconMind",      "badge-general"),
}

CONF_CSS = {"high":"conf-high","medium":"conf-medium","low":"conf-low","none":"conf-none"}

# ── Header ────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header" style="
    background-image: linear-gradient(rgba(0,20,40,0.82), rgba(0,30,20,0.88)),
        url('https://images.unsplash.com/photo-1518770660439-4636190af475?w=1400&q=80');
    background-size: cover;
    background-position: center;
    padding: 2rem 2.5rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    border: 1px solid rgba(29,158,117,0.4);
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
">
    <h2 style="margin:0;font-size:1.8rem;color:#ffffff;font-weight:600;letter-spacing:0.01em;">
        🔬 SiliconMind
    </h2>
    <p style="margin:6px 0 0;color:rgba(255,255,255,0.75);font-size:0.92rem;letter-spacing:0.02em;">
        Multi-Agent DFT &amp; Semiconductor Validation AI &nbsp;·&nbsp; Northumbria University
    </p>
    <div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap;">
        <span style="background:rgba(29,158,117,0.25);border:1px solid rgba(29,158,117,0.5);color:#5de8b8;padding:3px 10px;border-radius:20px;font-size:11px;font-weight:600;">6 Specialist Agents</span>
        <span style="background:rgba(29,158,117,0.25);border:1px solid rgba(29,158,117,0.5);color:#5de8b8;padding:3px 10px;border-radius:20px;font-size:11px;font-weight:600;">9 Domain Tools</span>
        <span style="background:rgba(29,158,117,0.25);border:1px solid rgba(29,158,117,0.5);color:#5de8b8;padding:3px 10px;border-radius:20px;font-size:11px;font-weight:600;">Pinecone RAG</span>
        <span style="background:rgba(29,158,117,0.25);border:1px solid rgba(29,158,117,0.5);color:#5de8b8;padding:3px 10px;border-radius:20px;font-size:11px;font-weight:600;">Verifier Loop</span>
        <span style="background:rgba(29,158,117,0.25);border:1px solid rgba(29,158,117,0.5);color:#5de8b8;padding:3px 10px;border-radius:20px;font-size:11px;font-weight:600;">Live Research</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    api_key = st.text_input("Anthropic API Key", type="password", placeholder="sk-ant-...")
    if api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key

    st.divider()
    st.markdown("### 🤖 Agent Architecture")
    st.markdown("""
    <div style='font-size:12px;line-height:1.8;'>
    <b>Orchestrator</b> routes to:<br>
    <span class='agent-badge badge-atpg'>⚡ ATPG</span>Fault models, coverage<br>
    <span class='agent-badge badge-mbist'>🧠 MBIST</span>Memory test, repair<br>
    <span class='agent-badge badge-scan_debug'>🔍 Scan Debug</span>Chain failures, bring-up<br>
    <span class='agent-badge badge-jtag'>🔌 JTAG</span>Boundary scan, TAP<br>
    <span class='agent-badge badge-research'>📰 Research</span>ArXiv, Semantic Scholar<br>
    <span class='agent-badge badge-general'>🔬 General</span>Cross-domain, interview
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 📚 Knowledge Base (RAG)")
    use_rag  = st.toggle("Use uploaded documents", value=False)
    doc_tabs = st.tabs(["📄 Files", "🔗 URL"])

    with doc_tabs[0]:
        uploaded = st.file_uploader("PDF, TXT, DOCX, PPTX",
                                     type=["pdf","txt","docx","pptx"],
                                     accept_multiple_files=True)
        if uploaded and st.button("📥 Index Documents", use_container_width=True):
            total = 0
            with st.spinner("Indexing to Pinecone..."):
                for f in uploaded:
                    text, fname = extract_text(f)
                    chunks = smart_chunk(text, fname)
                    total += upsert_chunks(chunks)
            st.session_state.indexed = True
            st.success(f"✅ {total} chunks stored in Pinecone")

    with doc_tabs[1]:
        url_input = st.text_input("ArXiv or paper URL",
                                   placeholder="https://arxiv.org/abs/...")
        if st.button("➕ Add URL", use_container_width=True) and url_input:
            vs = init_vectorstore()
            with st.spinner("Fetching..."):
                text, label = extract_from_url(url_input)
                if text:
                    chunks = smart_chunk(text, label)
                    n = index_to_chromadb(chunks, vs)
                    st.session_state.indexed = True
                    st.success(f"✅ {n} chunks added")
                else:
                    st.error("Could not fetch URL")

    doc_count = get_doc_count()
    if doc_count > 0:
        st.info(f"📦 {doc_count} chunks stored in Pinecone")
    else:
        st.info("📦 No documents uploaded yet")

    st.divider()
    st.markdown("### 🎯 Active Topics")
    topic_list    = ["Scan Chain / EDT","ATPG / Fault Models","MBIST",
                     "JTAG / Boundary Scan","Silicon Bring-up","Interview Prep"]
    active_topics = [t for t in topic_list if st.checkbox(t, value=True)]

    st.divider()
    # Feedback stats
    stats = get_stats()
    if stats["total_ratings"] > 0:
        st.markdown("### 📊 Answer Quality")
        st.metric("Satisfaction", f"{stats['satisfaction_pct']}%",
                  f"{stats['total_ratings']} ratings")
    st.divider()
    st.markdown("### 💬 Chat Sessions")
    sessions = get_sessions()
    session_names = [s["session"] for s in sessions] + ["+ New Session"]
    chosen = st.selectbox("Load session", session_names, index=0)
    if chosen == "+ New Session":
        new_name = st.text_input("Session name", placeholder="e.g. scan_debug_28nm")
        if new_name:
            st.session_state["current_session"] = new_name
    else:
        if st.button("📂 Load", use_container_width=True):
            st.session_state["current_session"] = chosen
            st.session_state.messages = load_history(chosen)
            st.rerun()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("""
    <div style='font-size:11px;color:#888;margin-top:1rem;'>
    v2.0 · Multi-agent · Tool use · RAG<br>
    Confidence scoring · Feedback loop<br>
    Claude Sonnet · ChromaDB · ArXiv<br>
    LD7237 · MSc · Northumbria University
    </div>""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────
if "messages"     not in st.session_state: st.session_state.messages     = []
if "orchestrator" not in st.session_state: st.session_state.orchestrator = None
if "current_session" not in st.session_state: st.session_state["current_session"] = "default"

# ── Suggestions ───────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("**💡 Try asking — each routes to a different specialist agent:**")
    cols = st.columns(2)
    suggestions = [
        "What causes scan chain failures in silicon bring-up?",
        "Calculate fault coverage: 95000 detected out of 98000 stuck-at faults",
        "Compare fault models for a 7nm automotive SoC",
        "Generate a Tessent script for scan insertion",
        "Walk me through the MBIST March C- algorithm",
        "Parse this Tessent report: Fault Coverage = 96.45%, Aborted = 234",
        "Find latest research papers on EDT scan compression",
        "Give me a JTAG TAP controller debug checklist",
    ]
    for i, s in enumerate(suggestions):
        if cols[i % 2].button(s, use_container_width=True, key=f"sug_{i}"):
            st.session_state["pending_prompt"] = s
            st.rerun()

# ── Helper: render one assistant message ─────────────────────────
def render_assistant_msg(msg, idx):
    label, css = AGENT_LABELS.get(msg.get("agent","general"), ("🔬 SiliconMind","badge-general"))
    tools_html  = "".join(
        f'<span class="tool-chip">🔧 {t}</span>'
        for t in msg.get("tools_used", [])
    )
    st.markdown(f'<span class="agent-badge {css}">{label}</span>{tools_html}',
                unsafe_allow_html=True)

    # Confidence badge (Sprint 2 — from ORAssistant)
    conf = msg.get("confidence", {})
    if conf and conf.get("level") and conf["level"] != "none":
        conf_css = CONF_CSS.get(conf["level"], "conf-none")
        icons = {"high":"🟢","medium":"🟡","low":"🔴","none":"⚪"}
        icon  = icons.get(conf["level"], "⚪")
        st.markdown(f'<span class="{conf_css}">{icon} {conf["label"]}</span>',
                    unsafe_allow_html=True)
    # Verifier loop badge
    verifier = msg.get("verifier", {})
    if verifier:
        icon  = "✅" if verifier.get("passed") else "⚠️"
        iters = verifier.get("iterations", 1)
        score = verifier.get("score", 0)
        st.markdown(
            f'<span style="background:#f0f2f6;border:1px solid #dee2e6;'
            f'padding:4px 10px;border-radius:8px;font-size:12px;color:#495057;">'
            f'{icon} Verifier: score {score}/10 · {iters} iteration(s)</span>',
            unsafe_allow_html=True
    )

    # Answer
    answer = msg["content"]
    # If answer contains a Tessent script, render it nicely
    if "set_context" in answer or "read_verilog" in answer or "set_fault_type" in answer:
        parts = answer.split("```")
        for j, part in enumerate(parts):
            if j % 2 == 0:
                if part.strip():
                    st.markdown(part)
            else:
                code = part.replace("tcl\n","").replace("tcl","")
                st.markdown(f'<div class="script-box">{code}</div>', unsafe_allow_html=True)
    else:
        st.markdown(answer)

    # Sources from RAG
    if msg.get("sources"):
        st.markdown("**📄 From your docs:** " + " ".join(
            f'<span style="background:#E1F5EE;color:#0F6E56;padding:2px 8px;'
            f'border-radius:10px;font-size:11px;margin-right:4px;">{s}</span>'
            for s in msg["sources"]
        ), unsafe_allow_html=True)

    # Live papers
    if msg.get("papers"):
        with st.expander(f"📰 {len(msg['papers'])} research paper(s) used"):
            for p in msg["papers"]:
                link = (f'<a href="{p["url"]}" target="_blank">{p["title"]}</a>'
                        if p.get("url") else p.get("title",""))
                st.markdown(
                    f'<div class="paper-card">{link}<br>'
                    f'<span style="color:#666;">{p.get("authors","")} · '
                    f'{p.get("published","")} · {p.get("source","")}</span><br>'
                    f'{p.get("summary","")}</div>',
                    unsafe_allow_html=True
                )

    # Thumbs up/down (Sprint 2 — from ORAssistant)
    col1, col2, _ = st.columns([1, 1, 10])
    q = ""
    for m in reversed(st.session_state.messages[:idx]):
        if m["role"] == "user":
            q = m["content"]
            break
    if col1.button("👍", key=f"up_{idx}", help="Helpful"):
        log_feedback(q, msg.get("agent",""), msg["content"], 1,
                     msg.get("tools_used",[]), msg.get("confidence",{}).get("label",""))
        st.toast("Thanks for the feedback! 👍")
    if col2.button("👎", key=f"dn_{idx}", help="Not helpful"):
        log_feedback(q, msg.get("agent",""), msg["content"], -1,
                     msg.get("tools_used",[]), msg.get("confidence",{}).get("label",""))
        st.toast("Noted — we'll improve! 👎")


# ── Chat History ──────────────────────────────────────────────────
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"], avatar="👤" if msg["role"]=="user" else "🔬"):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_assistant_msg(msg, idx)

# ── Input ─────────────────────────────────────────────────────────
prompt = st.chat_input("Ask SiliconMind anything about DFT or semiconductor validation...")

# Pick up suggestion button clicks
if not prompt and st.session_state.get("pending_prompt"):
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        st.error("⚠️ Enter your Anthropic API key in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role":"user","content":prompt})
    save_message("user", prompt, session=st.session_state.get("current_session","default"))
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🔬"):
        with st.spinner("SiliconMind thinking..."):
            if st.session_state.orchestrator is None:
                st.session_state.orchestrator = Orchestrator()

            # RAG retrieval with confidence scoring (Sprint 2)
            local_context, local_sources, confidence = "", [], {}
            if use_rag:
                local_context, local_sources, confidence = search_chunks(prompt)

            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]

            result = st.session_state.orchestrator.run(
                question=prompt,
                history=history,
                active_topics=active_topics,
                local_context=local_context,
                local_sources=local_sources,
                confidence=confidence
            )

        new_msg = {
            "role":       "assistant",
            "content":    result["answer"],
            "agent":      result["agent"],
            "tools_used": result.get("tools_used", []),
            "papers":     result.get("papers", []),
            "sources":    result.get("sources", []),
            "confidence": result.get("confidence", {}),
            "verifier":   result.get("verifier", {})
        }
        render_assistant_msg(new_msg, len(st.session_state.messages))
        st.session_state.messages.append(new_msg)
        save_message("assistant", result["answer"], agent=result["agent"],
             tools=result.get("tools_used",[]),
             session=st.session_state.get("current_session","default"))
