# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Streamlit-based semantic search engine for academic documents (CS-4015 Agentic AI, HW1 Phase 1). Retrieves documents by meaning using sentence-transformer embeddings and vector databases.

## Tech Stack

- **Streamlit** — GUI
- **LangChain** + **langchain-huggingface** + **langchain-community** — orchestration
- **sentence-transformers** — embedding models (all-MiniLM-L6-v2, all-mpnet-base-v2, etc.)
- **FAISS / Chroma** — vector stores (user-selectable at runtime)

## Commands

```bash
pip install -r requirement.txt   # install dependencies
python app/main.py               # launch the app (wraps streamlit run app/gui.py)
streamlit run app/gui.py         # alternative direct launch
```

## Project Structure

```
app/
  main.py              # Entry point — launches Streamlit
  gui.py               # Streamlit UI (data selection, embedding config, search)
  config.py            # Paths, model lists, defaults
  data_loader.py       # Load .txt files, chunk with RecursiveCharacterTextSplitter
  embedding_manager.py # Create HuggingFaceEmbeddings, build & persist FAISS/Chroma stores
  search_engine.py     # similarity_search_with_score wrapper, relevance scoring
data/                  # .txt documents (12 sample academic files included)
embeddings/            # (reserved for future use)
Vector_Store/          # Runtime-generated FAISS/Chroma indexes (gitignored)
experiments/report/    # Report template
```

## Key Constraints

- **Nothing hard-coded:** Datasets, embedding models, and vector DB choice are all user-selectable through the GUI sidebar.
- **Minimum 10-15 documents** required for a meaningful dataset.

## Architecture

1. **Data Selection** — Upload .txt files or browse `data/` folder; shows doc count, sizes, per-document details.
2. **Embedding & Storage** — User picks model + vector DB + chunk settings in sidebar; `embedding_manager.py` builds and persists the index.
3. **Semantic Retrieval** — Query input + top-k slider; `search_engine.py` runs `similarity_search_with_score`, converts distance to `1/(1+d)` relevance, returns ranked results.
4. **Session state** — Streamlit `st.session_state` holds loaded documents, chunks, vector store instance, and flags across reruns.
