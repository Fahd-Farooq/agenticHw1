import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DATA_DIR,
    VECTOR_STORE_DIR,
    EMBEDDING_MODELS,
    VECTOR_STORES,
    DEFAULT_TOP_K,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
)
from data_loader import (
    load_documents_from_uploaded,
    load_documents_from_paths,
    chunk_documents,
    get_dataset_stats,
)
from embedding_manager import create_embeddings, create_vector_store
from search_engine import semantic_search

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Research Assistant - Semantic Search",
    layout="wide",
)

st.title("AI Research Assistant")
st.caption("Semantic Search Module  —  Phase 1")

# ── Session state initialisation ─────────────────────────────────────────────

if "documents" not in st.session_state:
    st.session_state.documents = []
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "embeddings_generated" not in st.session_state:
    st.session_state.embeddings_generated = False
if "current_model" not in st.session_state:
    st.session_state.current_model = None
if "current_store_type" not in st.session_state:
    st.session_state.current_store_type = None

# ── Sidebar – Configuration ──────────────────────────────────────────────────

with st.sidebar:
    st.header("Configuration")

    st.subheader("Embedding Model")
    embedding_model = st.selectbox(
        "Hugging Face Model",
        EMBEDDING_MODELS,
        help="sentence-transformers model used to generate document embeddings",
    )

    st.subheader("Vector Database")
    vector_store_type = st.selectbox(
        "Vector Store",
        VECTOR_STORES,
        help="Backend used to store and query embeddings",
    )

    st.subheader("Chunking Settings")
    chunk_size = st.slider(
        "Chunk Size (characters)", 100, 2000, DEFAULT_CHUNK_SIZE, step=50
    )
    chunk_overlap = st.slider(
        "Chunk Overlap (characters)", 0, 500, DEFAULT_CHUNK_OVERLAP, step=10
    )

    st.divider()
    st.caption("Change any setting above and re-generate embeddings to apply.")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Data Selection
# ══════════════════════════════════════════════════════════════════════════════

st.header("Step 1: Data Selection")

upload_tab, browse_tab = st.tabs(["Upload Files", "Browse Data Folder"])

# ── Upload tab ────────────────────────────────────────────────────────────────

with upload_tab:
    uploaded_files = st.file_uploader(
        "Upload text documents (.txt)",
        type=["txt"],
        accept_multiple_files=True,
        help="Select at least 10-15 text documents",
    )
    if uploaded_files:
        if st.button("Load Uploaded Documents", key="btn_load_upload"):
            docs = load_documents_from_uploaded(uploaded_files)
            # Persist copies into the data/ folder
            os.makedirs(DATA_DIR, exist_ok=True)
            for uf in uploaded_files:
                dest = os.path.join(DATA_DIR, uf.name)
                uf.seek(0)
                with open(dest, "wb") as fout:
                    fout.write(uf.read())
            st.session_state.documents = docs
            st.session_state.embeddings_generated = False
            st.session_state.vector_store = None
            st.success(f"Loaded {len(docs)} documents (also saved to data/ folder)")

# ── Browse tab ────────────────────────────────────────────────────────────────

with browse_tab:
    txt_files = sorted(
        [f for f in os.listdir(DATA_DIR) if f.endswith(".txt")]
    ) if os.path.isdir(DATA_DIR) else []

    if txt_files:
        selected_files = st.multiselect(
            "Select documents from data/ folder",
            txt_files,
            default=txt_files,
        )
        if selected_files:
            if st.button("Load Selected Documents", key="btn_load_browse"):
                paths = [os.path.join(DATA_DIR, f) for f in selected_files]
                docs = load_documents_from_paths(paths)
                st.session_state.documents = docs
                st.session_state.embeddings_generated = False
                st.session_state.vector_store = None
                st.success(f"Loaded {len(docs)} documents from data/ folder")
    else:
        st.info(
            "No .txt files found in the data/ folder. "
            "Upload files using the tab above, or place .txt files in the data/ directory."
        )

# ── Dataset statistics ────────────────────────────────────────────────────────

if st.session_state.documents:
    st.subheader("Dataset Statistics")
    stats = get_dataset_stats(st.session_state.documents)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", stats["num_documents"])
    c2.metric("Total Characters", f"{stats['total_characters']:,}")
    c3.metric("Avg Size", f"{stats['avg_document_size']:,.0f} chars")
    c4.metric("Min / Max", f"{stats['min_document_size']:,} / {stats['max_document_size']:,}")

    with st.expander("View Document Details"):
        for i, doc in enumerate(st.session_state.documents):
            src = doc.metadata.get("source", f"Document {i + 1}")
            st.write(f"**{src}** — {len(doc.page_content):,} characters")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Generate Embeddings
# ══════════════════════════════════════════════════════════════════════════════

st.header("Step 2: Generate Embeddings")

if not st.session_state.documents:
    st.warning("Load documents first (Step 1).")
else:
    st.write(
        f"**Model:** `{embedding_model}` | "
        f"**Vector Store:** `{vector_store_type}` | "
        f"**Chunk size:** {chunk_size} | **Overlap:** {chunk_overlap}"
    )

    if st.button("Generate Embeddings", type="primary"):
        progress = st.progress(0, text="Chunking documents...")

        chunks = chunk_documents(
            st.session_state.documents, chunk_size, chunk_overlap
        )
        st.session_state.chunks = chunks
        progress.progress(20, text=f"Created {len(chunks)} chunks. Loading model...")

        embeddings = create_embeddings(embedding_model)
        progress.progress(50, text="Building vector store...")

        vector_store = create_vector_store(
            chunks, embeddings, vector_store_type, VECTOR_STORE_DIR
        )

        st.session_state.vector_store = vector_store
        st.session_state.embeddings_generated = True
        st.session_state.current_model = embedding_model
        st.session_state.current_store_type = vector_store_type

        progress.progress(100, text="Done!")
        st.success(
            f"Generated embeddings for {len(chunks)} chunks "
            f"using **{embedding_model}** and stored in **{vector_store_type}**."
        )

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Semantic Search
# ══════════════════════════════════════════════════════════════════════════════

st.header("Step 3: Semantic Search")

if not st.session_state.embeddings_generated:
    st.warning("Generate embeddings first (Step 2).")
else:
    st.write(
        f"Searching with **{st.session_state.current_model}** "
        f"on **{st.session_state.current_store_type}** index "
        f"({len(st.session_state.chunks)} chunks)"
    )

    query = st.text_input(
        "Enter your search query",
        placeholder="e.g., What is backpropagation?",
    )
    top_k = st.slider("Number of results (Top-K)", 1, 20, DEFAULT_TOP_K)

    if st.button("Search", type="primary") and query:
        with st.spinner("Searching..."):
            results = semantic_search(
                st.session_state.vector_store, query, top_k
            )

        if results:
            st.subheader(f"Top {len(results)} Results")
            for i, r in enumerate(results, start=1):
                with st.container(border=True):
                    cols = st.columns([5, 1])
                    cols[0].markdown(
                        f"**#{i}** — Source: `{r['source']}`"
                    )
                    cols[1].markdown(
                        f"**Relevance:** {r['relevance']:.4f}"
                    )
                    st.markdown(r["content"])
        else:
            st.info("No results found for this query.")
