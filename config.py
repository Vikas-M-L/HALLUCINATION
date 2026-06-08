import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN", "")
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")

# --- LLM Provider Base URLs ---
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# --- Default LLM (used for claim extraction) ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_MAX_TOKENS = 512
LLM_TEMPERATURE = 0.2
LLM_RETRY_ATTEMPTS = 3

# --- Contrastive Generator: Defender & Critic (with fallbacks) ---
# Defender: Groq (primary) → DeepSeek (backup)
DEFENDER_PROVIDER = os.getenv("DEFENDER_PROVIDER", "groq")
DEFENDER_MODEL = os.getenv("DEFENDER_MODEL", "llama-3.3-70b-versatile")
DEFENDER_FALLBACK_PROVIDER = os.getenv("DEFENDER_FALLBACK_PROVIDER", "deepseek")
DEFENDER_FALLBACK_MODEL = os.getenv("DEFENDER_FALLBACK_MODEL", "deepseek-chat")

# Critic: OpenRouter (primary) → Gemini (backup)
CRITIC_PROVIDER = os.getenv("CRITIC_PROVIDER", "openrouter")
CRITIC_MODEL = os.getenv("CRITIC_MODEL", "google/gemini-2.5-flash")
CRITIC_FALLBACK_PROVIDER = os.getenv("CRITIC_FALLBACK_PROVIDER", "gemini")
CRITIC_FALLBACK_MODEL = os.getenv("CRITIC_FALLBACK_MODEL", "gemini-2.5-flash")

# --- NLI Model ---
NLI_MODEL_NAME = "facebook/bart-large-mnli"

# --- Stage 2: Triage Gate ---
TRIAGE_RISK_THRESHOLD = 0.05   # claims below this score are skipped (low risk)

# --- Stage 3B: Retrieval ---
RETRIEVAL_TOP_K = 5
FAISS_INDEX_PATH = "data/faiss_index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
USE_WEB_SEARCH = bool(SERPAPI_KEY)   # enable only if SerpAPI key provided

# --- Stage 4: Dependency Detection ---
SPACY_MODEL = "en_core_web_sm"
DEPENDENCY_ENTITY_OVERLAP_THRESHOLD = 0.5

# --- Stage 5: Fusion Weights ---
FUSION_WEIGHT_INTERNAL = 0.25
FUSION_WEIGHT_EXTERNAL = 0.75
# When avg source credibility >= this, boost external weight
HIGH_CREDIBILITY_THRESHOLD = 0.7
HIGH_CREDIBILITY_EXTERNAL_WEIGHT = 0.85

# --- Stage 6: Decision Thresholds ---
VERDICT_VERIFIED_THRESHOLD = 0.65
VERDICT_HALLUCINATION_THRESHOLD = 0.45

# --- Results ---
RESULTS_DIR = "results"
