# core/validator.py

from core.llm import call_ollama_stream


def validate_answer(context, question, answer, model_name="phi3:mini"):
    """
    Second-pass validation of answer reliability.
    Returns reliability score (1-10).
    """

    if not context:
        return None  # Nothing to validate

    validation_prompt = f"""
You are an AI system validator.

Given:

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
{answer}

Evaluate whether the answer is fully supported by the context.

Respond ONLY with a number from 1 to 10:
1 = Not supported at all
10 = Fully supported and accurate

Only output the number.
"""

    full_response = ""

    for chunk in call_ollama_stream(validation_prompt, model_name):
        full_response += chunk

    try:
        score = int("".join(filter(str.isdigit, full_response))[:2])
        score = max(1, min(score, 10))
    except:
        score = None

    return score