import streamlit as st
import tempfile
import os
from rag import load_pdf, create_vector_store, create_chain, ask_question

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chat with PDF",
    page_icon="📄",
    layout="wide"
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
.stApp { background: #0a0a0f; color: #e8e8f0; }
.hero { background: linear-gradient(135deg, #0f0f1a, #1a0a2e); border: 1px solid #2a2a4a; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; }
.hero-title { font-size: 2rem; font-weight: 700; background: linear-gradient(135deg, #a78bfa, #60a5fa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0; }
.hero-sub { color: #6b7280; font-size: 0.95rem; margin: 0; }
.chat-box { background: #0f0f1a; border: 1px solid #1e1e3a; border-radius: 12px; padding: 1.2rem; max-height: 480px; overflow-y: auto; margin-bottom: 1rem; }
.msg-user { display: flex; justify-content: flex-end; margin-bottom: 1rem; }
.msg-user .bubble { background: linear-gradient(135deg, #4f46e5, #7c3aed); color: white; padding: 0.75rem 1.1rem; border-radius: 18px 18px 4px 18px; max-width: 75%; font-size: 0.92rem; }
.msg-ai { display: flex; gap: 0.6rem; margin-bottom: 1rem; }
.msg-ai .bubble { background: #1a1a2e; border: 1px solid #2a2a4a; color: #d1d5db; padding: 0.75rem 1.1rem; border-radius: 4px 18px 18px 18px; max-width: 75%; font-size: 0.92rem; line-height: 1.6; }
.avatar { width: 32px; height: 32px; background: linear-gradient(135deg, #0ea5e9, #6366f1); border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.stButton > button { background: linear-gradient(135deg, #4f46e5, #7c3aed) !important; border: none !important; border-radius: 10px !important; color: white !important; font-weight: 600 !important; }
.stTextInput > div > div > input { background: #1a1a2e !important; border: 1px solid #2a2a4a !important; border-radius: 10px !important; color: #e8e8f0 !important; }
</style>
""", unsafe_allow_html=True)

# ─── Session State ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chain" not in st.session_state:
    st.session_state.chain = None
if "pdf_loaded" not in st.session_state:
    st.session_state.pdf_loaded = False

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <p class="hero-title">📄 Chat with PDF</p>
    <p class="hero-sub">Upload any PDF and ask questions — powered by RAG + Llama 3</p>
</div>
""", unsafe_allow_html=True)

# ─── Layout ────────────────────────────────────────────────────────────────────
left, right = st.columns([1, 2], gap="large")

# ─── LEFT: Upload ───────────────────────────────────────────────────────────────
with left:
    st.markdown("#### 📂 Upload PDF")
    uploaded = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")

    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            filepath = tmp.name

        if not st.session_state.pdf_loaded:
            with st.spinner("Reading PDF and building knowledge base..."):
                chunks = load_pdf(filepath)
                vector_store = create_vector_store(chunks)
                st.session_state.chain = create_chain(vector_store)
                st.session_state.pdf_loaded = True

        st.success(f"✅ {uploaded.name} loaded!")
        st.markdown(f"<span style='color:#6b7280;font-size:0.85rem'>Ask anything about this document</span>", unsafe_allow_html=True)

        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.session_state.pdf_loaded = False
            st.session_state.chain = None
            st.rerun()

# ─── RIGHT: Chat ────────────────────────────────────────────────────────────────
with right:
    st.markdown("#### 💬 Ask Questions")

    # Chat history
    chat_html = '<div class="chat-box">'
    if not st.session_state.messages:
        chat_html += '<div style="color:#374151;text-align:center;padding:2rem">Upload a PDF and ask your first question ✨</div>'
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            chat_html += f'<div class="msg-user"><div class="bubble">{msg["content"]}</div></div>'
        else:
            chat_html += f'<div class="msg-ai"><div class="avatar">📄</div><div class="bubble">{msg["content"]}</div></div>'
    chat_html += '</div>'
    st.markdown(chat_html, unsafe_allow_html=True)

    # Input
    col1, col2 = st.columns([5, 1])
    with col1:
        question = st.text_input("Ask anything...", placeholder="e.g. What is this document about?", label_visibility="collapsed")
    with col2:
        send = st.button("Send →")

    if send and question:
        if not st.session_state.chain:
            st.warning("⚠️ Please upload a PDF first!")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.spinner("Thinking..."):
                answer = ask_question(st.session_state.chain, question, [(m["content"], st.session_state.messages[i+1]["content"]) for i, m in enumerate(st.session_state.messages[:-1]) if m["role"] == "user"])
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.rerun()