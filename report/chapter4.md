# CHAPTER 4: IMPLEMENTATION

## 4.1 Tools and Technologies Used

### 4.1.1 Programming Languages

**Python 3.10+**
Python was selected as the primary programming language due to its extensive ecosystem of machine learning, natural language processing, and web development libraries. All modules including claim extraction, triage scoring, contrastive generation, NLI scoring, retrieval, fusion, decision, evaluation, and the interactive dashboard were developed using Python.

### 4.1.2 Machine Learning and NLP Frameworks

**PyTorch (≥ 2.2.0)**
PyTorch served as the underlying deep learning framework for loading and running the NLI model (facebook/bart-large-mnli). It provided GPU acceleration support and efficient tensor operations required for real-time NLI inference.

**Transformers (≥ 4.40.0)**
The HuggingFace Transformers library was used for loading pretrained NLI models. The AutoTokenizer and AutoModelForSequenceClassification classes were used to load facebook/bart-large-mnli with proper tokenization and inference pipelines.

**Sentence-Transformers (≥ 3.0.0)**
The Sentence-Transformers library was used for generating dense sentence embeddings using the all-MiniLM-L6-v2 model. These embeddings were used for FAISS index construction and semantic re-ranking of retrieved passages.

**spaCy (≥ 3.7.0)**
spaCy was used for Named Entity Recognition (NER) in Stage 4 dependency detection. The en_core_web_sm model was loaded to extract entities from claims for cross-claim overlap analysis.

**FAISS-CPU (≥ 1.8.0)**
Facebook AI Similarity Search (FAISS) was used for building and querying the local vector index. FAISS IndexFlatIP with L2-normalized vectors was used for cosine similarity-based passage retrieval.

### 4.1.3 LLM Integration

**OpenAI Python SDK (≥ 1.30.0)**
The OpenAI Python client library was used for all LLM API calls. All five supported providers (Groq, OpenRouter, Gemini, DeepSeek, and Ollama) expose OpenAI-compatible chat completion endpoints, enabling a unified multi-provider client implementation with automatic fallback support.

**Groq**
Groq was used as the primary LLM provider for claim extraction (Stage 1) and defender argument generation (Stage 3A). The llama-3.3-70b-versatile model was accessed via Groq's high-speed inference API at api.groq.com/openai/v1.

**OpenRouter**
OpenRouter was used as the primary provider for critic argument generation (Stage 3A), providing access to Google's gemini-2.5-flash model through a unified API gateway at openrouter.ai/api/v1.

**Google Gemini API**
The Google Gemini API served as the fallback provider for critic argument generation when OpenRouter was unavailable, providing direct access to gemini-2.5-flash via generativelanguage.googleapis.com.

**DeepSeek**
DeepSeek served as the fallback provider for defender argument generation, providing access to the deepseek-chat model when Groq was unavailable.

**Ollama**
Ollama was retained as an optional fully offline fallback for local LLM inference with models such as gemma2:2b, providing an OpenAI-compatible API at localhost:11434/v1.

### 4.1.4 Data and Retrieval Libraries

**Wikipedia (≥ 1.4.0)**
The Wikipedia Python library was used for retrieving article summaries and content from the Wikipedia API for external evidence gathering.

**Google-Search-Results (≥ 2.4.2)**
The SerpAPI Python client was used for performing web search queries and retrieving search result snippets for additional external evidence.

**NumPy (≥ 1.26.0)**
NumPy was used for numerical computations, vector operations, FAISS index construction, and cosine similarity calculations.

**Pandas (≥ 2.2.0)**
Pandas was used for organizing evaluation results, generating CSV reports, and creating structured data summaries.

### 4.1.5 Evaluation and Visualization

**Scikit-learn (≥ 1.4.0)**
Scikit-learn was used for computing classification metrics including Precision, Recall, and F1-Score using the sklearn.metrics module.

**Streamlit (≥ 1.29.0)**
Streamlit was used for building the interactive web dashboard that provides visual exploration of detection results with gauge charts, bar charts, evidence viewers, and contrastive argument displays.

**Plotly (≥ 5.18.0)**
Plotly was used for creating interactive visualizations within the Streamlit dashboard including gauge indicators, bar charts, and horizontal score comparison plots.

### 4.1.6 Configuration and Utilities

**Python-dotenv (≥ 1.0.0)**
Python-dotenv was used for loading environment variables from .env files, enabling secure configuration of API keys and runtime parameters.

**Datasets (≥ 2.19.0)**
The HuggingFace Datasets library was used as a fallback mechanism for loading the TruthfulQA benchmark directly from HuggingFace Hub when local JSON files are unavailable.

## 4.2 Implementation Procedure

### 4.2.1 Environment Setup

The development environment was configured with Python 3.10+ and the required dependencies. The implementation supports both Windows and Linux platforms with Unicode-safe output handling.

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/macOS

# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Configure environment
cp .env.example .env
# Edit .env with API keys:
#   GROQ_API_KEY      (Defender primary)
#   DEEPSEEK_API_KEY  (Defender backup)
#   OPENROUTER_API_KEY (Critic primary)
#   GOOGLE_API_KEY    (Critic backup)

# Build FAISS index
python build_faiss_index.py
```

### 4.2.2 Code Development

The implementation was organized into four primary packages:

**models/ — Model Wrappers**

- `llm_client.py`: Multi-provider LLM client supporting Groq, OpenRouter, Gemini, DeepSeek, and Ollama backends. Includes `chat()` for single-provider calls and `chat_with_fallback()` for automatic failover to backup providers. Uses cached singleton clients per provider.
- `nli_model.py`: BART-large-MNLI loader with proper premise-hypothesis NLI scoring. Uses lazy loading to initialize the model only on first use.

**pipeline/ — 6-Stage Pipeline Modules**

- `claim_extractor.py` (Stage 1): LLM-powered claim decomposition using Groq/llama-3.3-70b with JSON parsing, regex fallback, and post-processing filters to remove meta-commentary.
- `triage_gate.py` (Stage 2): Risk scoring using surface heuristics including base risk floor (0.1), uncertainty markers, numeric patterns, number words, superlative language, and named entity density.
- `contrastive_generator.py` (Stage 3A): Defender argument generation via Groq (fallback: DeepSeek) and critic argument generation via OpenRouter (fallback: Gemini API), using structured system prompts and role-specific instructions.
- `nli_scorer.py` (Stage 3A): NLI asymmetry computation measuring the difference between defender and critic entailment scores.
- `retriever.py` (Stage 3B): Multi-source retrieval combining FAISS local index, Wikipedia API, and SerpAPI web search with deduplication and semantic re-ranking.
- `recency_credibility.py` (Stage 3B): Source credibility scoring from domain database and publication recency scoring with exponential decay.
- `nli_verifier.py` (Stage 3B): Sentence-level NLI verification with weighted aggregation across passages and signal amplification for strong entailment/contradiction.
- `dependency_detector.py` (Stage 4): spaCy NER-based entity extraction, Jaccard overlap computation, and hallucination signal propagation across dependent claims.
- `fusion.py` (Stage 5): Adaptive weighted fusion with dynamic weight adjustment based on average source credibility.
- `decision.py` (Stage 6): Threshold-based verdict generation with confidence scoring and structured output formatting.

**evaluation/ — Benchmarking Tools**

- `evaluate.py`: Main evaluation loop supporting TruthfulQA and HaluEval benchmarks with per-sample timing and CSV/JSON output.
- `ablation.py`: Ablation study runner testing 7 pipeline variants with comparative metric reporting.
- `metrics.py`: Classification metrics (F1, Precision, Recall), Expected Calibration Error (ECE), and latency statistics computation.

**Root-Level Scripts**

- `main.py`: CLI entry point orchestrating the full pipeline with --text, --file, --json arguments and formatted console output.
- `dashboard.py`: Streamlit interactive dashboard with sidebar controls, visual results, gauge charts, and evidence viewers.
- `build_faiss_index.py`: FAISS index builder with 77 built-in passages and support for custom text files and directories.

### 4.2.3 Key Implementation Details

**Claim Extraction (Stage 1):**
The claim extractor uses a carefully engineered system prompt that instructs the LLM to decompose text without fact-checking or modifying claims. Output is parsed as a JSON array with fallback to line-by-line parsing. Post-processing filters remove claims that begin with meta-commentary such as "This claim is false" or "Actually,".

**Triage Gate (Stage 2):**
The triage gate assigns a minimum base risk score of 0.1 to all claims, ensuring no factual claim is blindly auto-verified. Risk signals include: uncertainty language (+0.1 per marker, max 0.3), numeric digits (+0.08 per number, max 0.2), number words (+0.08 per word, max 0.2), year references (+0.15), percentages (+0.1), superlative/absolute language (+0.08 per marker, max 0.2), and named entity density (+0.05 per entity, max 0.25).

**NLI Verification (Stage 3B):**
Retrieved passages are split into sentences, and each sentence is individually scored against the claim using NLI. The best entailing and best contradicting sentences are identified per passage. Scores are aggregated using weighted averaging with passage credibility weights. Strong signals (max entailment or contradiction > 0.5) are amplified by a factor of 1.3 to ensure decisive evidence dominates.

**Temporal Validation and FAISS Retrieval:**
Query vectors are L2-normalized before FAISS search to ensure proper cosine similarity computation with the IndexFlatIP index. Retrieved passages are deduplicated by text prefix and re-ranked by semantic similarity when more candidates are available than the top-K threshold.

## 4.3 Challenges Faced During Implementation

**LLM Output Parsing:**
LLM outputs for claim extraction often deviated from the requested JSON array format, including markdown formatting, bullet points, or conversational responses. Solution: Multi-strategy parsing with JSON regex extraction, line-by-line fallback, and robust error handling.

**Triage Gate False Negatives:**
The initial triage gate used only digit-based numeric detection, causing claims with number words (e.g., "three legs") to receive zero risk scores and be auto-verified. Solution: Added number word detection, base risk floor, and superlative language markers.

**FAISS Index Compatibility:**
The FAISS index was built using IndexFlatIP (inner product) on normalized vectors, but the retriever initially used L2-distance scoring formulas. Solution: Updated retriever to normalize query vectors and use inner product similarity scores directly.

**NLI Model Memory:**
Loading facebook/bart-large-mnli requires approximately 1.6 GB of memory. Combined with the LLM and embedding models, total memory usage exceeded 4 GB. Solution: Lazy model loading with global singletons ensures each model is loaded only once and only when first needed.

**Unicode Output on Windows:**
Windows terminal encodings often do not support Unicode characters used in the formatted output. Solution: Automatic stdout reconfiguration to UTF-8 encoding at startup.

## 4.4 Solutions and Workarounds

| Challenge | Solution |
|-----------|----------|
| LLM output format variability | Multi-strategy parsing (JSON regex + line fallback) |
| Triage false negatives | Base risk floor + number word detection + superlatives |
| FAISS scoring mismatch | Query normalization + direct cosine similarity |
| High memory usage | Lazy model loading with global singletons |
| Unicode on Windows | Automatic UTF-8 stdout reconfiguration |
| API rate limits | Exponential backoff retry logic (3 attempts) |
| LLM provider downtime | Automatic fallback (Groq→DeepSeek, OpenRouter→Gemini) |
| Small model hallucinations | Upgraded to 70B defender + Gemini critic |
| Missing dependencies | Graceful fallbacks (FAISS→Wikipedia→web search) |
| Noisy NLI scores | Sentence-level scoring + signal amplification |
