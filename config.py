# ==========================================================
# Lumora AI Configuration
# ==========================================================

# --------------------------
# App Info
# --------------------------
APP_NAME = "Lumora AI"
APP_VERSION = "1.0"
APP_TAGLINE = "Intelligent. Local. Limitless."

# --------------------------
# Embedding Settings
# --------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
VECTOR_STORE_PATH = "vector_store/index.pkl"
RETRIEVAL_TOP_K = 3

# --------------------------
# LLM Settings
# --------------------------
DEFAULT_LLM_MODEL = "llama3"
VISION_MODEL = "llava:latest"
AUTO_ROUTING_ENABLED = True

# --------------------------
# Feature Flags
# --------------------------
ENABLE_RAG = True
ENABLE_MEMORY = True
ENABLE_ANALYTICS = True
ENABLE_VOICE = True
ENABLE_VISION = True

# --------------------------
# Performance
# --------------------------
MAX_RESPONSE_TOKENS = 2048