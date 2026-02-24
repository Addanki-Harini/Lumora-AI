import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MEMORY_INDEX_FILE = "memory/memory_index.pkl"

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def load_memory_index():
    if not os.path.exists(MEMORY_INDEX_FILE):
        return None, []

    with open(MEMORY_INDEX_FILE, "rb") as f:
        return pickle.load(f)


def save_memory_index(index, memories):
    os.makedirs("memory", exist_ok=True)
    with open(MEMORY_INDEX_FILE, "wb") as f:
        pickle.dump((index, memories), f)


def add_memory(text):
    index, memories = load_memory_index()

    embedding = embedding_model.encode([text]).astype("float32")

    if index is None:
        dimension = embedding.shape[1]
        index = faiss.IndexFlatL2(dimension)

    index.add(embedding)
    memories.append(text)

    save_memory_index(index, memories)


def retrieve_memory(query, k=2):
    index, memories = load_memory_index()

    if index is None or len(memories) == 0:
        return []

    query_embedding = embedding_model.encode([query]).astype("float32")
    distances, indices = index.search(query_embedding, k)

    results = []
    for idx in indices[0]:
        if idx < len(memories):
            results.append(memories[idx])

    return results