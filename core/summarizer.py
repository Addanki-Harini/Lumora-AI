from core.llm import call_ollama_stream

def summarize_chat(chat_history):
    conversation_text = ""

    for role, message in chat_history:
        conversation_text += f"{role}: {message}\n"

    prompt = f"""
Summarize the following conversation in a concise way,
keeping important context for future discussion:

{conversation_text}

Summary:
"""

    full_summary = ""
    for chunk in call_ollama_stream(prompt, model_name="phi3:mini"):
        full_summary += chunk

    return full_summary