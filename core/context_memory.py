# core/context_memory.py

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Embedding model for memory
memory_model = SentenceTransformer("all-MiniLM-L6-v2")

memory_index = None
memory_texts = []


def add_to_memory(text):
    global memory_index, memory_texts

    embedding = memory_model.encode(text)
    embedding = np.array([embedding]).astype("float32")
    faiss.normalize_L2(embedding)

    if memory_index is None:
        dimension = embedding.shape[1]
        memory_index = faiss.IndexFlatIP(dimension)

    memory_index.add(embedding)
    memory_texts.append(text)


def retrieve_memory(query, top_k=2):
    global memory_index, memory_texts

    if memory_index is None or not memory_texts:
        return []

    query_embedding = memory_model.encode(query)
    query_embedding = np.array([query_embedding]).astype("float32")
    faiss.normalize_L2(query_embedding)

    scores, indices = memory_index.search(query_embedding, top_k)

    results = []
    for idx in indices[0]:
        if 0 <= idx < len(memory_texts):
            results.append(memory_texts[idx])

    return results