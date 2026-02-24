# core/router.py

import re
from typing import Dict


# -----------------------------
# Query Classification Engine
# -----------------------------

def classify_query(query: str) -> Dict[str, int]:
    """
    Returns scoring dictionary for query types.
    More flexible than direct if-else matching.
    """

    query_lower = query.lower()

    scores = {
        "mcq": 0,
        "coding": 0,
        "dsa": 0,
        "analysis": 0,
        "summarization": 0,
        "general": 0
    }

    # -----------------------------
    # MCQ Detection
    # -----------------------------
    mcq_patterns = ["a)", "b)", "c)", "d)"]
    if any(p in query_lower for p in mcq_patterns):
        scores["mcq"] += 3

    # -----------------------------
    # Coding Detection
    # -----------------------------
    coding_keywords = [
        "code", "implement", "python", "java",
        "function", "bug", "error", "algorithm",
        "script", "compile"
    ]
    if any(k in query_lower for k in coding_keywords):
        scores["coding"] += 2

    # -----------------------------
    # DSA Detection
    # -----------------------------
    dsa_keywords = [
        "binary search", "tree", "graph",
        "linked list", "stack", "queue",
        "complexity", "recursion", "heap",
        "sorting", "dynamic programming"
    ]
    if any(k in query_lower for k in dsa_keywords):
        scores["dsa"] += 2

    # -----------------------------
    # Analytical Detection
    # -----------------------------
    if re.search(r"\b(compare|difference|analyze|evaluate|pros|cons|impact)\b", query_lower):
        scores["analysis"] += 2

    # -----------------------------
    # Summarization Detection
    # -----------------------------
    if re.search(r"\b(summarize|summary|brief|shorten|condense)\b", query_lower):
        scores["summarization"] += 2

    # -----------------------------
    # Length-Based Boost
    # -----------------------------
    if len(query.split()) > 25:
        scores["analysis"] += 1

    # Default fallback
    scores["general"] += 1

    return scores


# -----------------------------
# Model Routing Engine
# -----------------------------

def route_model(query: str) -> str:
    """
    Selects best model based on scoring.
    """

    scores = classify_query(query)
    best_mode = max(scores, key=scores.get)

    routing_map = {
    "mcq": "phi3:mini",
    "coding": "codellama:latest",
    "dsa": "codellama:latest",
    "analysis": "mistral:latest",
    "summarization": "mistral:latest",
    "general": "phi3:mini"
}

    selected_model = routing_map.get(best_mode, "llama3")

    return selected_model


# -----------------------------
# Multimodal Routing (Future Ready)
# -----------------------------

def detect_input_type(user_input, image_uploaded=False, voice_input=False):
    """
    Determines whether input is text, image, or voice.
    """
    if image_uploaded:
        return "image"

    if voice_input:
        return "voice"

    return "text"


def route_multimodal(user_input, image_uploaded=False, voice_input=False):
    """
    Routes model considering multimodal input.
    """

    input_type = detect_input_type(user_input, image_uploaded, voice_input)

    if input_type == "image":
        return "llava:latest"  # Ollama vision model

    if input_type == "voice":
        # Voice will be transcribed first
        return route_model(user_input)

    return route_model(user_input)