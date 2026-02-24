# core/analytics.py

from collections import Counter
import datetime


def log_query(analytics_state, model_used, used_rag, used_vision, used_voice, response_length):
    timestamp = datetime.datetime.now()

    analytics_state["total_queries"] += 1
    analytics_state["model_usage"][model_used] += 1

    if used_rag:
        analytics_state["rag_count"] += 1

    if used_vision:
        analytics_state["vision_count"] += 1

    if used_voice:
        analytics_state["voice_count"] += 1

    analytics_state["response_lengths"].append(response_length)
    analytics_state["timestamps"].append(timestamp)


def initialize_analytics():
    return {
        "total_queries": 0,
        "model_usage": Counter(),
        "rag_count": 0,
        "vision_count": 0,
        "voice_count": 0,
        "response_lengths": [],
        "timestamps": []
    }