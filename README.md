# 🔍 Hallucination Detection Framework

A 6-stage hybrid pipeline for detecting hallucinated claims in LLM-generated text, combining **Contrastive Reasoning**, **RAG-based Retrieval**, and **NLI Verification**.

> Built for academic research (EMNLP / AAAI submission).

---

## 🏗️ Architecture

The pipeline processes input text through 6 sequential stages:

```
Input Text
  │
  ▼
┌─────────────────────────────────────┐
│  Stage 1: Claim Extraction          │  Decompose into atomic claims
└────────────────┬────────────────────┘
                 ▼
┌─────────────────────────────────────┐
│  Stage 2: Triage Gate               │  Risk-score claims, skip low-risk
└────────────────┬────────────────────┘
                 ▼
┌──────────────────┬──────────────────┐
│  Stage 3A:       │  Stage 3B:       │
│  Contrastive     │  RAG Retrieval + │
│  Generation +    │  Recency/Cred +  │
│  NLI Asymmetry   │  NLI Verify      │
│  (Internal)      │  (External)      │
└────────┬─────────┴────────┬─────────┘
         ▼                  ▼
┌─────────────────────────────────────┐
│  Stage 4: Dependency Detection      │  Cross-claim propagation
└────────────────┬────────────────────┘
                 ▼
┌─────────────────────────────────────┐
│  Stage 5: Hybrid Fusion             │  Weighted signal combination
└────────────────┬────────────────────┘
                 ▼
┌─────────────────────────────────────┐
│  Stage 6: Confidence-Weighted       │  VERIFIED / HALLUCINATION / ABSTAINED
│           Decision                  │
└─────────────────────────────────────┘
```

### Stage Details

| Stage | Module | Description |
|-------|--------|-------------|
| **1** | `claim_extractor.py` | LLM-powered decomposition of text into atomic, verifiable claims |
| **2** | `triage_gate.py` | Risk scoring to skip obviously safe claims (reduces latency) |
| **3A** | `contrastive_generator.py` + `nli_scorer.py` | Generates defender/critic arguments, measures NLI asymmetry |
| **3B** | `retriever.py` + `recency_credibility.py` + `nli_verifier.py` | Wikipedia + web search retrieval, source scoring, NLI verification |
| **4** | `dependency_detector.py` | Entity overlap detection + score propagation across dependent claims |
| **5** | `fusion.py` | Adaptive weighted fusion of internal and external signals |
| **6** | `decision.py` | Threshold-based verdict with confidence scoring |

---

## ⚙️ Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) (for local LLM) **or** [OpenRouter API key](https://openrouter.ai) (for cloud LLM)

### 1. Clone & Create Virtual Environment

```bash
git clone <repository-url>
cd code

python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` with your settings:

```env
# === LLM Provider ===
# Option A: Local (Ollama) — no API key needed
LLM_PROVIDER=ollama
LLM_MODEL=gemma2:2b

# Option B: Cloud (OpenRouter) — requires API key
# LLM_PROVIDER=openrouter
# LLM_MODEL=google/gemma-4-31b-it:free
# LLM_MODEL=nvidia/nemotron-3-super-120b-a12b:free
# OPENROUTER_API_KEY=sk-or-v1-your-key-here

# === Optional API Keys ===
# HuggingFace (for gated models)
HUGGINGFACE_TOKEN=hf_your_token_here

# SerpAPI (enables live web search in Stage 3B)
SERPAPI_KEY=your_serpapi_key_here
```

### 4. Set Up Local LLM (Ollama)

```bash
# Install Ollama from https://ollama.com
# Then pull the model:
ollama pull gemma2:2b
```

The framework uses Ollama's OpenAI-compatible API (`localhost:11434/v1`), so no code changes are needed — just set `LLM_PROVIDER=ollama` in `.env`.

---

## 🚀 Usage

### CLI Mode

```bash
# Single text verification
python main.py --text "Einstein won the Nobel Prize for the theory of relativity."

# Verify from a file
python main.py --file input.txt

# JSON output
python main.py --text "The Great Wall is visible from space." --json

# Read from stdin
echo "Water boils at 100°C at sea level." | python main.py
```

**Example output:**
```
────────────────────────────────────────────────────────────
  HALLUCINATION DETECTION RESULTS  (2 claims)
────────────────────────────────────────────────────────────

[✓] VERIFIED  (score=0.9007, conf=0.2507)
    Claim: Einstein won the Nobel Prize.
    Evidence [web]: The Nobel Prize in Physics 1921 was awarded to Albert Einstein...

[✗] HALLUCINATION FLAGGED  (score=0.2682, conf=0.1818)
    Claim: Einstein won the Nobel Prize for the theory of relativity.
    Evidence [wikipedia]: Albert Einstein... was awarded for the photoelectric effect...

────────────────────────────────────────────────────────────
```

### Streamlit Dashboard

```bash
streamlit run dashboard.py
```

Opens an interactive web UI at `http://localhost:8501` with:

- 🎛️ **Sidebar controls** — toggle individual pipeline stages, switch fusion modes
- 📝 **Text input** — enter custom text or use quick examples
- 📊 **Visual results** — gauge charts, bar charts, and detailed claim-by-claim breakdowns
- 🛡️ **Contrastive arguments** — view the defender/critic reasoning
- 📄 **Evidence viewer** — inspect retrieved passages with credibility scores

---

## 📊 Evaluation & Benchmarks

### Run Evaluation

```bash
# Evaluate on both benchmarks
python -m evaluation.evaluate --dataset both --limit 50

# Evaluate on a specific benchmark
python -m evaluation.evaluate --dataset truthfulqa --limit 100
python -m evaluation.evaluate --dataset halueval --limit 100
```

Supported benchmarks:
- **TruthfulQA** — loaded from HuggingFace or local `data/benchmarks/truthfulqa.json`
- **HaluEval** — loaded from local `data/benchmarks/halueval.json`

### Run Ablation Studies

```bash
python -m evaluation.ablation --dataset halueval --limit 30
```

Tests 7 ablation variants to measure each component's contribution:

| Variant | Description |
|---------|-------------|
| `full` | Complete pipeline (baseline) |
| `no_contrastive` | Skip Stage 3A (internal score = 0.5) |
| `no_rag` | Skip Stage 3B (external score = 0.5) |
| `no_dependency` | Skip Stage 4 propagation |
| `no_triage` | Process all claims (no risk filtering) |
| `internal_only` | Fusion uses only contrastive signal |
| `external_only` | Fusion uses only RAG signal |

### Metrics

| Metric | Description |
|--------|-------------|
| **Precision** | Fraction of VERIFIED predictions that are correct |
| **Recall** | Fraction of actual verified claims detected |
| **F1 Score** | Harmonic mean of precision and recall |
| **ECE** | Expected Calibration Error (10-bin) |
| **Latency** | Per-sample timing (mean, median, p90, p99) |

Results are saved to the `results/` directory as CSV and JSON.

---

## 📁 Project Structure

```
code/
├── main.py                    # CLI entry point — orchestrates the 6-stage pipeline
├── dashboard.py               # Streamlit interactive web dashboard
├── config.py                  # Central configuration (models, thresholds, API keys)
├── requirements.txt           # Python dependencies
├── .env                       # Environment variables (API keys, model settings)
├── .env.example               # Template for .env
│
├── models/                    # Model wrappers
│   ├── __init__.py
│   ├── llm_client.py          # OpenAI-compatible LLM client (Ollama / OpenRouter)
│   └── nli_model.py           # NLI model loader (facebook/bart-large-mnli)
│
├── pipeline/                  # 6-stage pipeline modules
│   ├── __init__.py
│   ├── claim_extractor.py     # Stage 1: Atomic claim extraction
│   ├── triage_gate.py         # Stage 2: Risk-based triage gate
│   ├── contrastive_generator.py # Stage 3A: Defender/critic argument generation
│   ├── nli_scorer.py          # Stage 3A: NLI asymmetry scoring
│   ├── retriever.py           # Stage 3B: Wikipedia + web search retrieval
│   ├── recency_credibility.py # Stage 3B: Source recency & credibility scoring
│   ├── nli_verifier.py        # Stage 3B: NLI-based passage verification
│   ├── dependency_detector.py # Stage 4: Cross-claim dependency detection
│   ├── fusion.py              # Stage 5: Adaptive weighted fusion
│   └── decision.py            # Stage 6: Confidence-weighted verdict
│
├── evaluation/                # Benchmarking & ablation tools
│   ├── __init__.py
│   ├── evaluate.py            # Main evaluation loop (TruthfulQA, HaluEval)
│   ├── ablation.py            # Ablation study runner (7 variants)
│   └── metrics.py             # F1, Precision, Recall, ECE, latency stats
│
├── data/                      # Data & indices
│   ├── faiss_index/           # FAISS vector index for retrieval
│   ├── benchmarks/            # Local benchmark datasets (JSON)
│   │   ├── truthfulqa.json
│   │   └── halueval.json
│   └── source_credibility.json # Domain credibility scores for Stage 3B
│
├── results/                   # Evaluation output (CSV, JSON)
└── venv/                      # Python virtual environment
```

---

## 🔧 Configuration

Key parameters in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `LLM_PROVIDER` | `ollama` | `ollama` (local) or `openrouter` (cloud) |
| `LLM_MODEL` | `gemma2:2b` | Model name (Ollama format or OpenRouter format) |
| `LLM_MAX_TOKENS` | `512` | Maximum token length for LLM responses |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature for LLM generation |
| `LLM_RETRY_ATTEMPTS` | `3` | Number of retries on LLM API failures |
| `NLI_MODEL_NAME` | `facebook/bart-large-mnli` | NLI model for entailment scoring |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence embedding model for retrieval |
| `TRIAGE_RISK_THRESHOLD` | `0.05` | Claims below this risk score are auto-verified |
| `RETRIEVAL_TOP_K` | `5` | Number of passages to retrieve |
| `DEPENDENCY_ENTITY_OVERLAP_THRESHOLD` | `0.5` | Entity overlap ratio to detect cross-claim deps |
| `FUSION_WEIGHT_INTERNAL` | `0.25` | Base weight for contrastive signal |
| `FUSION_WEIGHT_EXTERNAL` | `0.75` | Base weight for RAG signal |
| `HIGH_CREDIBILITY_THRESHOLD` | `0.7` | Source credibility ≥ this boosts external weight |
| `HIGH_CREDIBILITY_EXTERNAL_WEIGHT` | `0.85` | External weight when source credibility is high |
| `VERDICT_VERIFIED_THRESHOLD` | `0.65` | Score ≥ this → VERIFIED |
| `VERDICT_HALLUCINATION_THRESHOLD` | `0.45` | Score ≤ this → HALLUCINATION FLAGGED |

---

## 🤖 Models Used

| Model | Purpose | Size | Location |
|-------|---------|------|----------|
| `gemma2:2b` | Main LLM (claim extraction, reasoning) | ~1.6 GB | Local (Ollama) |
| `facebook/bart-large-mnli` | NLI classification (entailment/contradiction) | ~1.6 GB | Local (HuggingFace) |
| `all-MiniLM-L6-v2` | Sentence embeddings for retrieval | ~80 MB | Local (HuggingFace) |
| `en_core_web_sm` | SpaCy NER for dependency detection | ~12 MB | Local (SpaCy) |

---

## 🔄 Switching Between Local & Cloud LLM

**Local (Ollama) → Cloud (OpenRouter):**

```env
# .env
LLM_PROVIDER=openrouter
LLM_MODEL=google/gemma-4-31b-it:free
OPENROUTER_API_KEY=sk-or-v1-your-key-here
```

**Cloud (OpenRouter) → Local (Ollama):**

```env
# .env
LLM_PROVIDER=ollama
LLM_MODEL=gemma2:2b
```

---

## 📝 License

This project is for academic research purposes.

---

## 🙏 Acknowledgments

- [OpenRouter](https://openrouter.ai) — Free LLM API access
- [Ollama](https://ollama.com) — Local LLM inference
- [HuggingFace](https://huggingface.co) — NLI and embedding models
- [TruthfulQA](https://github.com/sylinrl/TruthfulQA) — Benchmark dataset
- [HaluEval](https://github.com/RUCAIBox/HaluEval) — Benchmark dataset