import streamlit as st
import os
import ollama
from sentence_transformers import SentenceTransformer
import config

from core.router import route_multimodal
from core.retrieval import retrieve_context
from core.memory import build_personalized_prompt
from core.context_memory import add_to_memory
from core.voice import record_audio, transcribe_audio, text_to_mp3
from core.llm import call_ollama_stream
from core.persistent_memory import load_memory, save_memory
from core.ingestion import ingest_pdf, load_vector_store
from core.analytics import initialize_analytics, log_query


# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(page_title=config.APP_NAME, layout="wide")

st.title(f"🧠 {config.APP_NAME}")
st.caption(config.APP_TAGLINE)


# ==========================================================
# SESSION STATE
# ==========================================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = load_memory()

if "analytics" not in st.session_state:
    st.session_state.analytics = initialize_analytics()

if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""

if "voice_query" not in st.session_state:
    st.session_state.voice_query = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


# ==========================================================
# LOAD EMBEDDINGS
# ==========================================================
@st.cache_resource
def load_model():
    return SentenceTransformer(config.EMBEDDING_MODEL)

embedding_model = load_model()

index, documents, metadata = load_vector_store()
if index is None:
    documents = []
    metadata = []


# ==========================================================
# MODEL SELECTOR
# ==========================================================
model_option = st.sidebar.selectbox(
    "🧠 Model",
    ["Auto", "llama3", "mistral", "deepseek", "llava"]
)


# ==========================================================
# SIDEBAR
# ==========================================================
st.sidebar.markdown("## 📂 Knowledge Base")

uploaded_pdf = st.sidebar.file_uploader("Upload PDF", type=["pdf"])

if uploaded_pdf and uploaded_pdf.name not in st.session_state.processed_files:
    os.makedirs("data", exist_ok=True)
    file_path = os.path.join("data", uploaded_pdf.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_pdf.getbuffer())

    ingest_pdf(file_path, embedding_model)

    st.sidebar.success("Indexed.")
    st.session_state.processed_files.append(uploaded_pdf.name)


uploaded_image = None
if config.ENABLE_VISION:
    uploaded_image = st.sidebar.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])


if config.ENABLE_VOICE:
    if st.sidebar.button("🎤 Record"):
        audio_path = record_audio(duration=5)
        st.session_state.voice_query = transcribe_audio(audio_path)


if st.sidebar.button("🗑 Clear Chat"):
    st.session_state.chat_history = []
    st.session_state.last_answer = ""
    st.session_state.voice_query = None
    save_memory([])
    st.rerun()


# ==========================================================
# CHAT DISPLAY
# ==========================================================
for role, message in st.session_state.chat_history:
    with st.chat_message("user" if role == "User" else "assistant"):
        st.markdown(message)


# ==========================================================
# INPUT
# ==========================================================
user_input = st.chat_input("Ask Lumora AI...")
query = st.session_state.voice_query or user_input


# ==========================================================
# PROCESS QUERY
# ==========================================================
if query:

    with st.chat_message("user"):
        st.markdown(query)

    # Model Selection
    if model_option == "Auto" and config.AUTO_ROUTING_ENABLED:
        model_name = route_multimodal(
            query,
            image_uploaded=uploaded_image is not None,
            voice_input=st.session_state.voice_query is not None
        )
    else:
        model_name = model_option if model_option != "Auto" else config.DEFAULT_LLM_MODEL

    used_rag = False
    used_vision = uploaded_image is not None
    used_voice = st.session_state.voice_query is not None

    context = ""

    if config.ENABLE_RAG and not used_vision and index and documents:
        context, scores = retrieve_context(
            query,
            embedding_model,
            index,
            documents,
            k=config.RETRIEVAL_TOP_K
        )
        if context.strip() != "":
            used_rag = True

    final_prompt = build_personalized_prompt(
        model_name,
        context,
        query,
        {"tone": "clear and concise"}
    )

    with st.chat_message("assistant"):
        response_container = st.empty()
        full_response = ""

        if used_vision:
            image_bytes = uploaded_image.getvalue()
            response = ollama.chat(
                model=config.VISION_MODEL,
                messages=[{
                    "role": "user",
                    "content": query,
                    "images": [image_bytes]
                }]
            )
            full_response = response["message"]["content"]
            response_container.markdown(full_response)

        else:
            for chunk in call_ollama_stream(final_prompt, model_name):
                full_response += chunk
                response_container.markdown(full_response)

    st.session_state.chat_history.append(("User", query))
    st.session_state.chat_history.append(("AI", full_response))
    save_memory(st.session_state.chat_history)

    if config.ENABLE_MEMORY:
        add_to_memory(f"User: {query}\nAI: {full_response}")

    if config.ENABLE_ANALYTICS:
        log_query(
            st.session_state.analytics,
            model_name,
            used_rag,
            used_vision,
            used_voice,
            len(full_response)
        )

    st.session_state.last_answer = full_response
    st.session_state.voice_query = None