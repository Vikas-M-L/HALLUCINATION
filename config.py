import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN", "")
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")

# --- LLM Settings ---
# Provider: 'ollama' for local models, 'openrouter' for cloud API
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma2:2b" if LLM_PROVIDER == "ollama" else "google/gemma-4-31b-it:free")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
LLM_MAX_TOKENS = 512
LLM_TEMPERATURE = 0.2
LLM_RETRY_ATTEMPTS = 3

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
