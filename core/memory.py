# core/memory.py

from core.context_memory import retrieve_memory


def build_personalized_prompt(model_name, context, query, preferences):

    tone = preferences.get("tone", "clear and concise")

    # ==========================================
    # 🔥 Retrieve Relevant Past Memory
    # ==========================================
    relevant_memory = retrieve_memory(query)
    memory_context = "\n".join(relevant_memory)

    # ==========================================
    # STRICT SOURCE ENFORCEMENT MODE (RAG)
    # ==========================================
    if context and context.strip() != "":

        prompt = f"""
You are an AI assistant.

Previous relevant conversation:
{memory_context}

STRICT RULES:
- You MUST answer ONLY using the provided context below.
- Do NOT use outside knowledge.
- If the answer cannot be found explicitly in the context,
  respond EXACTLY with:

"Information not found in provided documents."

------------------------
DOCUMENT CONTEXT:
{context}
------------------------

USER QUESTION:
{query}

Provide the answer in a {tone} manner.
"""

    # ==========================================
    # NORMAL MODE (No Document Context)
    # ==========================================
    else:

        prompt = f"""
You are an AI assistant.

Previous relevant conversation:
{memory_context}

Answer the following question in a {tone} manner:

{query}
"""

    return prompt