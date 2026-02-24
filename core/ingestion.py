# core/ingestion.py

import os
import pickle
import numpy as np
import faiss
from pypdf import PdfReader

VECTOR_STORE_PATH = "vector_store/index.pkl"


# ===============================
# Load Vector Store
# ===============================
def load_vector_store():
    if not os.path.exists(VECTOR_STORE_PATH):
        return None, [], []

    with open(VECTOR_STORE_PATH, "rb") as f:
        index, documents, metadata = pickle.load(f)

    return index, documents, metadata


# ===============================
# Save Vector Store
# ===============================
def save_vector_store(index, documents, metadata):
    os.makedirs("vector_store", exist_ok=True)

    with open(VECTOR_STORE_PATH, "wb") as f:
        pickle.dump((index, documents, metadata), f)


# ===============================
# Extract Text
# ===============================
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


# ===============================
# Chunk Text
# ===============================
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


# ===============================
# Ingest PDF (FAST VERSION)
# ===============================
def ingest_pdf(pdf_path, embedding_model):

    index, documents, metadata = load_vector_store()

    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text)

    if not chunks:
        return 0

    # 🔥 Use passed embedding model (NO reloading)
    embeddings = embedding_model.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")

    # Normalize for better similarity search
    faiss.normalize_L2(embeddings)

    if index is None:
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    documents.extend(chunks)

    filename = os.path.basename(pdf_path)
    metadata.extend([filename] * len(chunks))

    save_vector_store(index, documents, metadata)

    return len(chunks)


# ===============================
# Delete Document
# ===============================
def delete_document(doc_name, embedding_model):

    index, documents, metadata = load_vector_store()

    if not documents:
        return 0

    filtered_docs = []
    filtered_metadata = []

    for doc, meta in zip(documents, metadata):
        if meta != doc_name:
            filtered_docs.append(doc)
            filtered_metadata.append(meta)

    if not filtered_docs:
        if os.path.exists(VECTOR_STORE_PATH):
            os.remove(VECTOR_STORE_PATH)
        return 0

    embeddings = embedding_model.encode(filtered_docs, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    new_index = faiss.IndexFlatIP(dimension)
    new_index.add(embeddings)

    save_vector_store(new_index, filtered_docs, filtered_metadata)

    return len(filtered_docs)