# Overview

This project benchmarks **Mistral NeMo**, a competitive 12-billion-parameter multilingual language model, against the ITALIC Italian natural language understanding benchmark. It forms part of an MSc Artificial Intelligence project at **King's College London** — *"Exploring Modern Reasoning-Enabled Large Language Models for Language Understanding"* (supervisor: Dr. Helen Yannakoudakis) — which investigates how well modern large language models handle Italian cultural knowledge and linguistic competence.

Crucially, this is a **pure baseline evaluation**. No fine-tuning is performed, and there is no reasoning or chain-of-thought mode to consider. The project establishes a validated reference score that sits alongside the other models studied in the research: Llama 3.1 8B ITA (70.29%), Qwen3 8B, and Magistral Small (75.97%). Of all the models in the study, Mistral NeMo achieves the lowest overall score — a meaningful anchor that contextualises the gains made by fine-tuning and reasoning-capable alternatives.

---

# The Model

Mistral NeMo is a 12-billion-parameter decoder-only transformer developed jointly by **Mistral AI and NVIDIA**, released in July 2024 under an **Apache 2.0** licence [2]. Its release positioned it as a significant upgrade over the earlier Mistral 7B, offering a notably larger context window of 128,000 tokens and substantially improved multilingual capability.

Two properties make Mistral NeMo particularly relevant for Italian-language evaluation:

**The Tekken tokeniser.** Unlike earlier Mistral models, NeMo employs Tekken — a Tiktoken-based byte-pair encoding tokeniser trained across more than 100 languages. For Italian, Tekken is approximately **30% more efficient** than the SentencePiece tokenisers used by many peer models, compressing the same Italian text into fewer tokens. In a benchmark of 10,000 questions, this meaningfully reduces context consumption and inference time.

**Native multilingual pre-training.** Italian is one of eleven first-class supported languages in NeMo's pre-training corpus. This contrasts with community-adapted models such as Llama 3.1 8B ITA, which acquire Italian capability through a post-hoc fine-tuning stage rather than through the base training itself. Mistral NeMo's Italian proficiency is intrinsic to the model, not applied as a layer on top of a predominantly English foundation.

---

# The Benchmark Dataset

All models in this study are evaluated on **ITALIC** — *Italian Culture-Aware Natural Language Benchmark* — published at NAACL 2025 by Seveso et al. [1].

ITALIC comprises **10,000 multiple-choice questions** drawn entirely from authentic Italian public examination materials: professional qualification tests, academic entrance exams, and civic assessments. Critically, the questions are **written natively in Italian** rather than translated from English, eliminating the Anglo-centric bias that affects many multilingual benchmarks constructed through machine translation.

The dataset is organised into two macro-categories covering twelve fine-grained domains:

| Macro-category            | Domains                                                                               |
| ------------------------- | ------------------------------------------------------------------------------------- |
| **Culture & Commonsense** | Art History, Civic Education, Current Events, Geography, History, Literature, Tourism |
| **Language Capability**   | Lexicon, Morphology, Orthography, Synonyms & Antonyms, Syntax                         |

This structure allows the benchmark to distinguish between a model's factual cultural knowledge of Italy and its grammatical, syntactic, and lexical competence in the Italian language — a distinction that proves revealing when comparing results across models.

---

# Evaluation Methodology

The evaluation follows a straightforward zero-shot paradigm: the model receives each question formatted as a multiple-choice prompt in Italian, with no examples, no few-shot demonstrations, and no external retrieval. All inference is deterministic through greedy decoding, making results fully reproducible.

The model is prompted in Italian throughout — system turn, question body, and answer-extraction cue alike — and is expected to respond with a single letter identifying the correct option. A structured answer-extraction process then parses the model's output to identify that letter reliably, including handling cases where the model paraphrases or uses Italian phrasing rather than stating the answer directly.

```mermaid
flowchart TD
    A[ITALIC Test Set\n10,000 Italian MCQs] --> B[Prompt Construction\nZero-shot · Fully in Italian]
    B --> C[Mistral NeMo 12B\nGreedy Decoding · No Fine-Tuning]
    C --> D[Raw Model Output\nFree-text Italian response]
    D --> E[Answer Extraction\nRegex cascade · Italian-aware]
    E --> F{Answer found?}
    F -- Yes --> G[Exact Match Scoring\npredicted vs. correct letter]
    F -- No --> H[Marked Incorrect]
    G --> I[Per-Category Accuracy]
    H --> I
    I --> J[Overall Accuracy & Results]
```

The evaluation is intentionally lean. There are no fine-tuned variants, no reasoning modes, and no ablation studies within this repository. Its singular purpose is to produce a clean, validated baseline score against the published ITALIC figures — establishing what a competitive, natively multilingual model can achieve on Italian language tasks with no domain-specific adaptation whatsoever.

---

# Results

Mistral NeMo achieves an **overall accuracy of 68.68%** (three-run validated average) across all 10,000 ITALIC questions, aligning closely with the scores published in the original ITALIC paper [1] and confirming the benchmark implementation's correctness.

The per-category breakdown reveals a clear and consistent pattern:

- **Stronger performance on Culture & Commonsense tasks** — categories such as Current Events, Geography, and lexical knowledge score noticeably higher.
- **Weaker performance on Language Capability tasks** — morphology (52.14%), syntax (54.68%), and orthography (55.82%) present the greatest challenge, all scoring substantially below the overall mean.

This pattern is consistent with what the ITALIC authors observed across all 17 models they tested [1]: factual cultural knowledge is far more transferable across languages through multilingual pre-training than deep grammatical and morphological competence. A model can learn facts about Italian history from multilingual corpora, but mastering Italian morphological agreement or syntactic structure requires substantially denser Italian-language training signal.

The result also validates a key hypothesis of the study: **native multilingual design alone is insufficient** to achieve strong Italian linguistic performance. Despite Mistral NeMo's Tekken tokeniser advantage and first-class Italian pre-training, the model scores lower than the Italian-specialised Llama 3.1 8B ITA (70.29%) and substantially lower than the fine-tuned and reasoning-capable models in the project.

---

# Connection to the Wider Project

Within the broader research, Mistral NeMo occupies a specific and deliberate role: the **pure control baseline**. It is the lowest-scoring model in the study, and this is by design — not a failure of the evaluation, but the result it was designed to produce.

Several important comparisons emerge from this position:

- **Versus Llama 3.1 8B ITA (70.29%):** An Italian-specialised fine-tune of a smaller model outperforms a natively multilingual 12B model. This suggests that targeted Italian adaptation carries more weight than raw parameter count or multilingual pre-training breadth.
- **Versus fine-tuned models:** The gap between Mistral NeMo and fine-tuned Qwen3 or Magistral variants demonstrates the improvement achievable through supervised fine-tuning on Italian instruction data, even from a competitive starting point.
- **Versus Magistral Small (75.97%):** Mistral AI's own reasoning model, built on a larger 24B base and trained with reinforcement learning, substantially outperforms the NeMo baseline — illustrating both the value of scale and the contribution of explicit chain-of-thought reasoning on structured question answering.

Importantly, **there is no fine-tuning wiki for Mistral NeMo** within this project. The decision not to fine-tune the model was deliberate: it is the counterpoint, the anchor against which all adaptation strategies are measured. Its role is to answer the question — *what does a strong multilingual model achieve out of the box on Italian?* — so that every subsequent intervention can be fairly evaluated against that floor.

---

# References

1. Andrea Seveso, Daniele Potertì, Edoardo Federici, Mario Mezzanzanica, and Fabio Mercorio. "ITALIC: An Italian Culture-Aware Natural Language Benchmark." *Proceedings of NAACL 2025*, Long Papers, pp. 1469–1478. https://aclanthology.org/2025.naacl-long.68/
2. Mistral AI and NVIDIA. *Mistral NeMo* (2024). https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407

2. Mistral AI. "Mistral NeMo." Blog post, 18 July 2024. https://mistral.ai/news/mistral-nemo

3. Woosuk Kwon et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." *Proceedings of SOSP 2023*. https://arxiv.org/abs/2309.06180

4. Alkis Koudounas et al. "ITALIC: An Italian Intent Classification Dataset." *Interspeech 2023*, pp. 2153–2157. arXiv:2306.08502. *(Note: a distinct dataset from the ITALIC benchmark used in this project.)*

5. Maruf Bepary. "Exploring Modern Reasoning-Enabled Large Language Models for Language Understanding." MSc Artificial Intelligence Individual Project (7CCSMPRJ), King's College London, 2026. https://www.maruf-bepary.com/projects/alignment-in-large-language-models/report
