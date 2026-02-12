# Quick Start Guide

## Prerequisites

- Python 3.9 or later
- pip (comes with Python)

## 1. Create a virtual environment (recommended)

```bash
cd hw1-phase-1-semantic-search-module-Fahd-Farooq
python -m venv venv
```

Activate it:

- **Windows (Command Prompt):**
  ```
  venv\Scripts\activate
  ```
- **Windows (PowerShell):**
  ```
  venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```

  source venv/bin/activate
  ```

## 2. Install dependencies

```bash
pip install -r requirement.txt
```

This installs Streamlit, LangChain, sentence-transformers, FAISS, and Chroma. The first run will also download the selected embedding model (~80-400 MB depending on model).

## 3. Run the application

```bash
python app/main.py
```

Or run Streamlit directly:

```bash
streamlit run app/gui.py
```
run the streamlit command

The app will open in your browser at `http://localhost:8501`.

## 4. Using the application

### Step 1 — Load documents

- **Browse Data Folder tab:** 12 sample academic documents are pre-loaded in `data/`. Select all (default) or a subset and click **Load Selected Documents**.
- **Upload Files tab:** Drag-and-drop or browse for your own `.txt` files. Click **Load Uploaded Documents**. Uploaded files are also saved to `data/` for future use.

After loading, the app displays dataset statistics (document count, total size, per-document sizes).

### Step 2 — Generate embeddings

1. Use the **sidebar** to pick an embedding model, vector store (FAISS or Chroma), chunk size, and overlap.
2. Click **Generate Embeddings**. The progress bar will show: chunking, model loading, and index building.
   - First run downloads the model weights from Hugging Face (one-time).

### Step 3 — Search

1. Type a query in the search box.
2. Adjust the **Top-K** slider.
3. Click **Search**. Results appear ranked by relevance score.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Make sure the virtual environment is activated and you ran `pip install -r requirement.txt` |
| Model download is slow | This is a one-time download. Switch to `all-MiniLM-L6-v2` (smallest model, ~80 MB) for faster setup |
| Port 8501 already in use | Run `streamlit run app/gui.py --server.port 8502` to use a different port |
