from typing import List, Union


def calculate_confidence(scores: List[float]) -> float:
    """
    Converts similarity scores into a confidence percentage (0–100).

    Uses maximum similarity score as confidence basis.
    """

    if not scores:
        return 0.0

    max_score = max(scores)

    # Clamp safely between 0–1
    max_score = max(0.0, min(1.0, max_score))

    return max_score * 100


def is_reliable(
    context: Union[str, List[str]],
    scores: List[float],
    threshold: float = 0.65,
    strict_mode: bool = False,
) -> bool:
    """
    Determines whether retrieved knowledge is reliable enough.

    Parameters:
    - context: Retrieved text chunk(s)
    - scores: Similarity scores from FAISS
    - threshold: Minimum similarity required
    - strict_mode: If True, enforce stronger validation

    Returns:
    - bool: Whether the context is reliable
    """

    # No context retrieved
    if not context:
        return False

    # No similarity scores
    if not scores:
        return False

    max_score = max(scores)

    # Basic threshold check
    if max_score < threshold:
        return False

    # Strict Mode — enforce tighter confidence
    if strict_mode:
        # In strict mode, require higher confidence
        if max_score < 0.75:
            return False

        # Also ensure multiple chunks are consistent
        if len(scores) > 1:
            score_variation = max(scores) - min(scores)
            if score_variation > 0.4:
                return False

    return True


def get_guard_report(
    context: Union[str, List[str]],
    scores: List[float],
    threshold: float = 0.65,
    strict_mode: bool = False,
) -> dict:
    """
    Returns detailed reliability analysis.
    Useful for debugging and UI display.
    """

    confidence = calculate_confidence(scores)

    reliable = is_reliable(
        context=context,
        scores=scores,
        threshold=threshold,
        strict_mode=strict_mode,
    )

    return {
        "reliable": reliable,
        "confidence": confidence,
        "max_score": max(scores) if scores else 0.0,
        "threshold": threshold,
        "strict_mode": strict_mode,
    }