import os
import shutil
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma


def create_embeddings(model_name):
    """Instantiate a HuggingFace sentence-transformers embedding model."""
    return HuggingFaceEmbeddings(
        model_name=f"sentence-transformers/{model_name}",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_store(documents, embeddings, store_type, persist_dir):
    """Build a vector store from document chunks and persist it to disk."""
    os.makedirs(persist_dir, exist_ok=True)

    if store_type == "FAISS":
        faiss_path = os.path.join(persist_dir, "faiss_index")
        vector_store = FAISS.from_documents(documents, embeddings)
        vector_store.save_local(faiss_path)
        return vector_store

    if store_type == "Chroma":
        chroma_path = os.path.join(persist_dir, "chroma_db")
        if os.path.exists(chroma_path):
            shutil.rmtree(chroma_path)
        vector_store = Chroma.from_documents(
            documents, embeddings, persist_directory=chroma_path
        )
        return vector_store

    raise ValueError(f"Unsupported vector store type: {store_type}")
