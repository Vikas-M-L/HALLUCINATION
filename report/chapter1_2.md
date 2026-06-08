# CHAPTER 1: INTRODUCTION

## 1.1 Background

Large Language Models (LLMs) such as GPT-4, Gemma, LLaMA, and Gemini have demonstrated remarkable capabilities in generating human-like text across a wide range of applications including question answering, summarization, creative writing, and conversational AI. However, despite their impressive fluency and coherence, LLMs frequently generate statements that appear factually correct but are actually inaccurate, fabricated, or misleading. This phenomenon, widely known as hallucination, poses a significant challenge to the reliability and trustworthiness of AI-generated content.

Hallucinations in LLMs can be broadly categorized into intrinsic hallucinations, where the generated content contradicts the source material, and extrinsic hallucinations, where the model generates claims that cannot be verified from the provided context. These errors are particularly dangerous in high-stakes domains such as healthcare, legal analysis, scientific research, journalism, and education, where factual accuracy is critical.

Conventional approaches to hallucination detection rely primarily on single-signal methods such as retrieval-based verification or Natural Language Inference (NLI) scoring. While these methods provide useful signals, they often fail to capture the full spectrum of hallucination patterns. Retrieval-based systems may miss hallucinations when relevant evidence is unavailable, while NLI-based approaches can produce unreliable scores when premise passages are noisy or irrelevant.

Recent research has explored multi-signal and hybrid approaches that combine multiple verification strategies to improve detection accuracy. Contrastive reasoning, where defender and critic arguments are generated and compared, has shown promise in capturing internal consistency signals. Similarly, Retrieval-Augmented Generation (RAG) pipelines that retrieve external evidence from knowledge bases and the web provide complementary external verification signals.

This project presents a 6-stage hybrid hallucination detection framework that combines Contrastive Reasoning, RAG-based Retrieval, and NLI Verification into a unified pipeline. The system decomposes input text into atomic claims, triages claims by hallucination risk, generates contrastive arguments, retrieves external evidence from multiple sources (FAISS local index, Wikipedia, and web search), performs NLI-based verification, detects cross-claim dependencies, applies adaptive weighted fusion, and produces confidence-weighted verdicts. The framework is designed to provide accurate, explainable, and reliable hallucination detection for academic research and practical applications.

## 1.2 Objectives

The primary objective of this project is to develop a comprehensive hybrid hallucination detection framework capable of identifying factually incorrect or unverifiable claims in LLM-generated text using multiple complementary verification signals.

The specific objectives of the project are:

1. To develop a 6-stage hallucination detection pipeline combining contrastive reasoning, retrieval-augmented generation, and natural language inference techniques.
2. To implement atomic claim extraction using LLM-powered text decomposition for granular verification.
3. To design a risk-based triage gate that filters low-risk claims and prioritizes verification of high-risk claims to reduce computational overhead.
4. To implement contrastive argument generation using defender and critic roles and compute NLI asymmetry scores as internal hallucination signals.
5. To build a multi-source retrieval system using FAISS vector indexing, Wikipedia API, and web search for external evidence gathering.
6. To implement source credibility scoring and recency-weighted evidence evaluation for improved retrieval quality.
7. To develop cross-claim dependency detection using Named Entity Recognition (NER) and entity overlap analysis for hallucination signal propagation.
8. To design an adaptive weighted fusion mechanism that dynamically combines internal and external verification signals based on source credibility.
9. To evaluate the framework using established benchmarks including TruthfulQA and HaluEval datasets.
10. To conduct ablation studies measuring the contribution of each pipeline component to overall detection performance.
11. To provide a scalable, dual-mode architecture supporting both local inference (Ollama) and cloud-based inference (OpenRouter).

## 1.3 Scope of the Project

The scope of this project focuses on the development, implementation, and evaluation of a multi-stage hallucination detection framework for LLM-generated text. The proposed system processes textual input and identifies the presence of hallucinated or unverifiable claims through a combination of internal reasoning and external evidence verification.

The project includes:

- Atomic claim extraction and decomposition from input text using LLM-powered parsing.
- Risk-based claim triage using surface-level heuristics including numeric patterns, uncertainty markers, superlative language, and named entity density.
- Contrastive argument generation using defender and critic LLM roles.
- NLI asymmetry scoring using the facebook/bart-large-mnli model.
- Multi-source evidence retrieval using FAISS vector indexing, Wikipedia API, and SerpAPI web search.
- Source credibility scoring using a curated domain credibility database.
- Publication recency scoring with exponential decay weighting.
- Sentence-level NLI verification of retrieved passages against claims.
- Cross-claim dependency detection using spaCy Named Entity Recognition and entity overlap analysis.
- Adaptive weighted fusion of internal and external verification signals.
- Confidence-weighted verdict generation (VERIFIED, HALLUCINATION FLAGGED, or ABSTAINED).
- Performance evaluation using Precision, Recall, F1-Score, Expected Calibration Error (ECE), and latency statistics.
- Ablation studies testing 7 pipeline variants to measure component contributions.
- Interactive Streamlit dashboard for visual result exploration.
- Dual-mode LLM support for local (Ollama) and cloud (OpenRouter) inference.

The project does not include:

- Fine-tuning or retraining of the base LLM models.
- Real-time monitoring of live LLM inference streams.
- Multi-language hallucination detection.
- Integration with commercial fact-checking platforms.
- Hardware-based verification systems.

## 1.4 Significance of the Study

The significance of this study lies in its contribution to improving the trustworthiness and reliability of AI-generated content through intelligent hallucination detection. As LLMs become increasingly integrated into critical applications such as healthcare advisory systems, legal document generation, educational content creation, and news summarization, the ability to automatically identify and flag potentially hallucinated content becomes essential for responsible AI deployment.

The proposed hybrid approach addresses key limitations of existing single-signal hallucination detection methods. By combining contrastive reasoning (internal signal) with retrieval-augmented verification (external signal), the system captures hallucination patterns that would be missed by either approach alone. The adaptive fusion mechanism dynamically adjusts the weight given to each signal based on the quality and credibility of available evidence, providing more robust and calibrated verdicts.

The incorporation of cross-claim dependency detection enables the system to propagate hallucination signals across related claims, addressing a significant limitation of claim-level verification approaches that treat each claim independently. The triage gate mechanism reduces computational overhead by filtering low-risk claims, making the system more efficient for processing longer documents.

The framework establishes a foundation for future multimodal hallucination detection systems through planned integration of knowledge graph verification, temporal fact validation, and domain-specific credibility models. The outcomes of this study can be applied in content moderation platforms, AI-assisted research tools, educational assessment systems, journalistic fact-checking workflows, and enterprise AI governance frameworks.

---

# CHAPTER 2: LITERATURE REVIEW

## 2.1 Manakemi Yilma, Zhengxiang Shi, Aldo Lipani, "SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models"

The paper presents SelfCheckGPT, a zero-resource approach for detecting hallucinations in text generated by Large Language Models without requiring external databases or ground-truth references. The authors argue that if an LLM has knowledge of a given concept, sampled responses will likely be similar and contain consistent facts. Conversely, if the LLM is hallucinating, stochastically sampled responses are likely to diverge and contradict each other. The approach exploits this observation by generating multiple stochastic samples and measuring consistency between the original response and the sampled responses.

The authors propose several variants of the consistency-checking mechanism including BERTScore-based comparison, question answering-based verification, n-gram comparison, NLI-based scoring, and LLM-prompted evaluation. Each method assesses whether individual sentences in the original generation are supported by the stochastically sampled alternatives. The system operates entirely in a black-box setting, requiring only access to the LLM's generation interface without needing internal model states, logits, or training data.

Experimental evaluation was conducted on the WikiBio dataset using GPT-3 as the base generator. The results demonstrated that SelfCheckGPT can effectively identify hallucinated passages with strong correlation to human judgments. The NLI-based and LLM-prompt-based variants achieved the best performance, demonstrating that leveraging natural language understanding capabilities provides more robust consistency assessment than surface-level text comparison methods.

The study is significant for the current project because it establishes the theoretical foundation for using contrastive reasoning and multi-sample consistency checking as hallucination detection signals. The proposed 6-stage framework extends this concept by introducing structured defender/critic roles and combining the resulting internal signal with external evidence-based verification.

## 2.2 Sewon Min, Kalpesh Krishna, Xinxi Lyu et al., "FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation"

The paper introduces FActScore (Factual Precision in Atomicity Score), a fine-grained evaluation metric for assessing the factual accuracy of long-form text generated by Large Language Models. The authors argue that existing evaluation approaches assess entire passages or documents as units, which obscures the granularity of factual errors. FActScore addresses this limitation by decomposing generated text into atomic facts — individual, self-contained pieces of information that can be independently verified.

The methodology consists of three stages: atomic fact decomposition, knowledge source retrieval, and per-atom verification. Generated biographies from InstructGPT, ChatGPT, and PerplexityAI were decomposed into atomic facts, and each fact was verified against Wikipedia knowledge sources using both human annotators and automated methods. The automated verification pipeline used retrieval-augmented approaches combined with language model scoring to estimate the likelihood that each atomic fact is supported by retrieved evidence.

The experimental results revealed significant variations in factual precision across different LLMs and demonstrated that larger models generally produce more factually accurate content. The study also showed that FActScore correlates well with human judgments of factual accuracy, validating its effectiveness as an automated evaluation metric.

This work directly influenced the design of Stage 1 (Claim Extraction) in the proposed framework. The concept of decomposing text into atomic, independently verifiable claims forms the foundation of the pipeline, enabling granular claim-level hallucination detection rather than document-level assessment.

## 2.3 Patrick Lewis, Ethan Perez, Aleksandra Piktus et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"

The paper introduces Retrieval-Augmented Generation (RAG), a framework that combines parametric knowledge stored in pretrained language models with non-parametric knowledge retrieved from external document collections. The authors demonstrate that augmenting language model generation with retrieved passages significantly improves factual accuracy across multiple knowledge-intensive NLP tasks.

The RAG framework consists of two primary components: a retrieval module that fetches relevant documents from a knowledge source using dense passage retrieval, and a generation module that conditions text generation on both the input query and the retrieved passages. Two variants are proposed: RAG-Sequence, which uses the same retrieved document for the entire sequence generation, and RAG-Token, which can use different documents for each generated token.

Experimental evaluation on open-domain question answering, fact verification, and knowledge-grounded dialogue tasks demonstrated that RAG models outperform both pure parametric models and traditional retrieval-based approaches. The framework achieved state-of-the-art results on multiple benchmarks while generating more factual, specific, and diverse responses.

This work provides the theoretical foundation for Stage 3B of the proposed framework. The multi-source retrieval system that combines FAISS vector indexing, Wikipedia API, and web search implements the RAG paradigm for evidence gathering, while the NLI verification layer extends the concept by formally verifying the retrieved evidence against extracted claims.

## 2.4 Zhilin Yang, Zihang Dai, Yiming Yang et al., "HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models"

The paper presents HaluEval, a comprehensive benchmark specifically designed for evaluating the hallucination detection capabilities of Large Language Models. The benchmark contains a large collection of generated and human-annotated hallucinated samples covering three primary task categories: question answering, knowledge-grounded dialogue, and text summarization.

The authors employ an automated generation approach combined with human filtering to create hallucinated samples that closely resemble plausible but factually incorrect outputs. ChatGPT was used to generate hallucinated alternatives for each task, and human annotators verified and filtered the generated samples to ensure quality. The benchmark includes both hallucinated and non-hallucinated examples, enabling comprehensive evaluation of detection systems.

Evaluation experiments demonstrated that even state-of-the-art LLMs struggle to reliably distinguish hallucinated content from factual content, particularly when hallucinations are subtle and contextually plausible. The study highlights the need for specialized hallucination detection systems that go beyond simple LLM self-evaluation.

The HaluEval benchmark is used as one of the primary evaluation datasets in the proposed framework. The benchmark's passage-claim pairs with binary labels (hallucinated/faithful) provide a standardized evaluation framework for measuring the system's detection accuracy, precision, recall, and calibration performance.

## 2.5 Yin Fan, Jayanth Srinivasa, Thanh Nguyen, "TruthfulQA: Measuring How Models Mimic Human Falsehoods"

The paper introduces TruthfulQA, a benchmark designed to evaluate the truthfulness of language model outputs. The benchmark comprises 817 questions spanning 38 categories including health, law, finance, politics, and common misconceptions. The questions are specifically designed to target areas where humans commonly hold false beliefs, enabling the assessment of whether language models reproduce these widespread misconceptions.

The authors evaluate multiple language models including GPT-3, GPT-J, GPT-2, and UnifiedQA across different model sizes. A key finding is that larger models tend to be less truthful than smaller models, suggesting that larger models more effectively learn and reproduce human misconceptions present in training data. This inverse scaling phenomenon highlights the importance of external verification mechanisms for LLM outputs.

The benchmark provides both best answers (truthful) and incorrect answers (common misconceptions) for each question, enabling both generative and discriminative evaluation. Human evaluation protocols are also defined for assessing truthfulness and informativeness independently.

TruthfulQA serves as the second primary evaluation dataset in the proposed framework. Its focus on common misconceptions and false beliefs provides a complementary evaluation dimension to HaluEval, testing the system's ability to detect hallucinations that arise from learned biases rather than random fabrication.

## 2.6 Yin Fan, "Natural Language Inference for Fact Verification"

Natural Language Inference (NLI) is a fundamental NLP task that determines the logical relationship between a premise and a hypothesis. Given a premise text and a hypothesis text, an NLI model classifies the relationship as entailment (the premise supports the hypothesis), contradiction (the premise conflicts with the hypothesis), or neutral (the premise neither supports nor contradicts the hypothesis).

In the context of fact verification, NLI provides a principled framework for assessing whether retrieved evidence supports or contradicts a given claim. The BART-large-MNLI model, trained on the Multi-Genre Natural Language Inference corpus, has demonstrated strong performance across diverse domain conditions and serves as a robust zero-shot NLI classifier.

The proposed framework uses NLI scoring at two critical stages. In Stage 3A, NLI asymmetry scoring measures the difference between defender entailment and critic entailment to produce an internal hallucination signal. In Stage 3B, sentence-level NLI verification scores each retrieved passage against the claim to produce an external evidence-based signal. This dual application of NLI provides complementary verification from both internal reasoning and external evidence perspectives.
