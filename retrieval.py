import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load FAISS index
index = faiss.read_index("vector_store/index.faiss")

# Load metadata (stored texts)
with open("vector_store/metadata.pkl", "rb") as f:
    metadata = pickle.load(f)


def retrieve(query, top_k=3):
    # Embed query
    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    # Search FAISS
    distances, indices = index.search(query_embedding, top_k)

    contexts = []
    scores = []

    for i, idx in enumerate(indices[0]):
        if idx != -1:
            contexts.append(metadata[idx])
            scores.append(float(1 - distances[0][i]))  # convert distance to similarity

    return contexts, scores