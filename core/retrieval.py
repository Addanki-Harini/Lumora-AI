import numpy as np
import faiss


def retrieve_context(query, model, index, documents, k=3):
    """
    Retrieves top-k similar chunks using cosine similarity.
    """

    if index is None:
        return "", []

    # Encode query
    query_embedding = model.encode(query)

    # Convert to float32 and reshape
    query_embedding = np.array([query_embedding]).astype("float32")

    # Normalize (IMPORTANT for cosine similarity)
    faiss.normalize_L2(query_embedding)

    # Search
    scores, indices = index.search(query_embedding, k)

    results = []
    similarity_scores = []

    for i, idx in enumerate(indices[0]):
        if 0 <= idx < len(documents):
            results.append(documents[idx])
            similarity_scores.append(float(scores[0][i]))

    context = "\n\n".join(results)

    return context, similarity_scores