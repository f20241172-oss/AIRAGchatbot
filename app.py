import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_ollama import ChatOllama, OllamaEmbeddings

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Local AI RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS (Modern UI)
# ============================================================

st.markdown(
    """
<style>

/* Entire App */
.stApp {
    background: linear-gradient(
        135deg,
        #0f172a 0%,
        #111827 35%,
        #1e1b4b 100%
    );
    color: white;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(17, 24, 39, 0.85);
    border-right: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(12px);
}

/* Main container */
.main .block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

/* Headers */
.main-title {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}

.subtitle {
    color: #9ca3af;
    margin-bottom: 2rem;
}

/* Chat Bubbles */
.user-bubble {
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    padding: 1rem;
    border-radius: 18px;
    color: white;
    margin-bottom: 1rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
}

.assistant-bubble {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(10px);
    padding: 1rem;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 1rem;
    color: #f3f4f6;
}

/* Buttons */
.stButton > button {
    width: 100%;
    border-radius: 14px;
    border: none;
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    font-weight: 700;
    padding: 0.8rem;
    transition: 0.3s ease;
}

.stButton > button:hover {
    transform: scale(1.02);
    box-shadow: 0 0 18px rgba(99,102,241,0.45);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.05);
    border-radius: 16px;
    padding: 1rem;
    border: 1px solid rgba(255,255,255,0.08);
}

/* Chat input */
.stChatInput input {
    background: rgba(255,255,255,0.08) !important;
    color: white !important;
    border-radius: 16px !important;
}

/* Expanders */
.streamlit-expanderHeader {
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 10px;
}

::-webkit-scrollbar-thumb {
    background: #4f46e5;
    border-radius: 10px;
}

/* Source cards */
.source-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    padding: 1rem;
    border-radius: 14px;
    margin-top: 0.5rem;
}

/* Status badges */
.badge {
    display: inline-block;
    padding: 0.35rem 0.7rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
    margin-right: 0.5rem;
}

.badge-green {
    background: rgba(16,185,129,0.15);
    color: #34d399;
}

.badge-blue {
    background: rgba(59,130,246,0.15);
    color: #60a5fa;
}

</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# LOAD ENV
# ============================================================

load_dotenv()

VECTOR_STORE_DIR = "vector_store"

# ============================================================
# LLM + EMBEDDINGS
# ============================================================


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return OllamaEmbeddings(model="nomic-embed-text")


@st.cache_resource(show_spinner=False)
def get_llm(model_name="llama3.2"):
    return ChatOllama(
        model=model_name,
        temperature=0.3,
    )


# ============================================================
# DOCUMENT PROCESSING
# ============================================================


def load_document(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        temp_path = tmp_file.name

    if suffix == ".pdf":
        loader = PyPDFLoader(temp_path)
    elif suffix == ".txt":
        loader = TextLoader(temp_path)
    else:
        raise ValueError("Unsupported file type.")

    documents = loader.load()

    os.remove(temp_path)

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    return splitter.split_documents(documents)


def create_vectorstore(chunks):
    embeddings = get_embeddings()

    if os.path.exists(VECTOR_STORE_DIR):
        db = FAISS.load_local(
            VECTOR_STORE_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        db.add_documents(chunks)
    else:
        db = FAISS.from_documents(chunks, embeddings)

    db.save_local(VECTOR_STORE_DIR)

    return db


def load_vectorstore():
    embeddings = get_embeddings()

    if os.path.exists(VECTOR_STORE_DIR):
        return FAISS.load_local(
            VECTOR_STORE_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )

    return None


# ============================================================
# CONVERSATION CHAIN
# ============================================================


def get_conversation_chain(vectorstore, model_name):

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        k=8,
        output_key="answer",
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5},
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=get_llm(model_name),
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        verbose=False,
    )

    return chain


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chain" not in st.session_state:
    st.session_state.chain = None

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## ⚡ AI Settings")

    model_choice = st.selectbox(
        "Choose Local Model",
        ["llama3.2", "mistral", "llama3.1"],
    )

    st.markdown("---")

    uploaded_files = st.file_uploader(
        "📄 Upload PDF/TXT Files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if st.button("🚀 Process Documents"):

        if not uploaded_files:
            st.warning("Upload at least one file.")
        else:

            with st.spinner("Indexing documents locally..."):

                all_docs = []

                for file in uploaded_files:
                    docs = load_document(file)
                    all_docs.extend(docs)

                chunks = split_documents(all_docs)

                vectorstore = create_vectorstore(chunks)

                st.session_state.chain = get_conversation_chain(
                    vectorstore,
                    model_choice,
                )

            st.success("Documents indexed successfully!")

    st.markdown("---")

    st.markdown(
        """
<div class="source-card">
<h4>🧠 Local AI Stack</h4>

<span class="badge badge-green">Ollama</span>
<span class="badge badge-blue">FAISS</span>

<br><br>

✅ 100% Local  
✅ No API Costs  
✅ Private & Offline  

</div>
""",
        unsafe_allow_html=True,
    )

# ============================================================
# MAIN UI
# ============================================================

st.markdown(
    """
<div class="main-title">🤖 Local AI RAG Chatbot</div>
<div class="subtitle">
Chat with your PDFs using LangChain + Ollama + FAISS
</div>
""",
    unsafe_allow_html=True,
)

# ============================================================
# LOAD EXISTING VECTORSTORE
# ============================================================

if st.session_state.chain is None:

    existing_db = load_vectorstore()

    if existing_db:
        st.session_state.chain = get_conversation_chain(
            existing_db,
            model_choice,
        )

# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        bubble_class = (
            "user-bubble"
            if message["role"] == "user"
            else "assistant-bubble"
        )

        st.markdown(
            f"""
<div class="{bubble_class}">
{message["content"]}
</div>
""",
            unsafe_allow_html=True,
        )

# ============================================================
# CHAT INPUT
# ============================================================

prompt = st.chat_input("Ask something about your documents...")

if prompt:

    if st.session_state.chain is None:

        st.warning("Please upload and process documents first.")

    else:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        with st.chat_message("user"):
            st.markdown(
                f"""
<div class="user-bubble">
{prompt}
</div>
""",
                unsafe_allow_html=True,
            )

        with st.chat_message("assistant"):

            with st.spinner("🤔 Thinking locally..."):

                result = st.session_state.chain.invoke(
                    {"question": prompt}
                )

                answer = result["answer"]

                st.markdown(
                    f"""
<div class="assistant-bubble">
{answer}
</div>
""",
                    unsafe_allow_html=True,
                )

                with st.expander("📚 Sources Used"):

                    for i, doc in enumerate(
                        result["source_documents"], start=1
                    ):

                        source = doc.metadata.get(
                            "source",
                            "Unknown",
                        )

                        page = doc.metadata.get("page", "N/A")

                        st.markdown(
                            f"""
<div class="source-card">

### Source {i}

**File:** `{os.path.basename(source)}`  
**Page:** `{page}`

---
{doc.page_content[:500]}...

</div>
""",
                            unsafe_allow_html=True,
                        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

