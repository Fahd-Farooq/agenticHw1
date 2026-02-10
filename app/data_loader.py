import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def load_documents_from_uploaded(uploaded_files):
    """Load documents from Streamlit UploadedFile objects."""
    documents = []
    for file in uploaded_files:
        text = file.read().decode("utf-8")
        documents.append(Document(page_content=text, metadata={"source": file.name}))
        file.seek(0)
    return documents


def load_documents_from_paths(file_paths):
    """Load documents from a list of file paths on disk."""
    documents = []
    for path in file_paths:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        documents.append(
            Document(page_content=text, metadata={"source": os.path.basename(path)})
        )
    return documents


def chunk_documents(documents, chunk_size=500, chunk_overlap=50):
    """Split documents into smaller chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def get_dataset_stats(documents):
    """Return basic statistics about the loaded documents."""
    sizes = [len(doc.page_content) for doc in documents]
    total_chars = sum(sizes)
    return {
        "num_documents": len(documents),
        "total_characters": total_chars,
        "avg_document_size": total_chars / len(documents) if documents else 0,
        "min_document_size": min(sizes) if sizes else 0,
        "max_document_size": max(sizes) if sizes else 0,
    }
