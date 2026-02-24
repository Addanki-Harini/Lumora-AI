import numpy as np

SIMILARITY_THRESHOLD = 0.65  # You can tune later


def compute_confidence(scores):
    """
    Converts similarity scores into normalized confidence.
    """

    if not scores:
        return 0.0

    # For cosine similarity (IndexFlatIP), higher is better
    avg_score = float(np.mean(scores))

    # Normalize between 0–1 range
    confidence = max(0.0, min(avg_score, 1.0))

    return round(confidence, 3)


def is_reliable(scores):
    """
    Determines if retrieval is reliable.
    """

    confidence = compute_confidence(scores)

    return confidence >= SIMILARITY_THRESHOLD, confidence