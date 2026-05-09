# Overview

This repository benchmarks **Mistral NeMo** (`mistralai/Mistral-Nemo-Instruct-2407`) on the ITALIC dataset — a 10,000-question Italian multiple-choice benchmark covering cultural knowledge and linguistic capability. It is part of an MSc Artificial Intelligence project at **King's College London** entitled *"Exploring Modern Reasoning-Enabled Large Language Models for Language Understanding"* (supervisor: Dr. Helen Yannakoudakis), which investigates the performance gap between cultural knowledge and linguistic understanding in smaller LLMs for the Italian language.

Mistral NeMo serves as a **baseline/control** in the wider study alongside Llama 3.1 8B Ita. Unlike the reasoning-capable models also evaluated in the project (Qwen3, Magistral-Small), Mistral NeMo is a **standard non-reasoning model** — there is no chain-of-thought or thinking mode, and no fine-tuned variant is produced from this repository. Its role is to establish a validated reference point; the framework achieved a deviation of only **0.15 percentage points** from the published ITALIC benchmark figure, well within the ±1.5 pp specification threshold.

---

# Architecture

Mistral NeMo is a 12-billion-parameter decoder-only transformer, released on 18 July 2024 as a joint collaboration between Mistral AI and NVIDIA under an **Apache 2.0** licence.

| Property | Value |
|---|---|
| Parameters | 12B |
| Layers | 40 |
| Model dimension | 5,120 |
| Attention heads | 32 (Grouped Query Attention, 8 KV heads) |
| FFN dimension | 14,336 (SwiGLU activation) |
| Context window | 128K tokens |
| Positional encoding | RoPE (θ = 1,000,000) |
| Vocabulary | ~128,000 tokens |

## Tekken Tokeniser

Unlike earlier Mistral models (which used SentencePiece), NeMo introduces **Tekken** — a Tiktoken-based BPE tokeniser trained on over 100 languages. For Italian, Tekken is approximately **30% more efficient** than SentencePiece, compressing the same text into fewer tokens. This reduces context consumption and inference latency when processing Italian-language questions, and is a material advantage in this benchmark setting.

## Multilingual Design

Mistral NeMo is **natively multilingual by design**, with Italian listed explicitly as one of eleven first-class supported languages. This contrasts with Llama 3.1 8B Ita, which achieves Italian capability via a targeted community fine-tune on top of Meta's multilingual base. NeMo's Italian proficiency is baked into pre-training rather than added post-hoc.

---

# Benchmark Pipeline

```mermaid
flowchart TD
    A[nemo.ipynb] --> B[MistralBenchmarkConfig\nvalidate parameters]
    B --> C[MistralBenchmark.__init__\nsetup env · validate GPU · set seeds]
    C --> D[load_jsonl\nread data/test.jsonl\n10,000 questions]
    D --> E{max_eval_samples set?}
    E -- yes --> F[create_uniform_subset\nstratified sample by category]
    E -- no --> G[full 10,000 questions]
    F --> H[load_model\nvLLM LLM + SamplingParams]
    G --> H
    H --> I[smoke test\nsingle-question inference]
    I --> J[evaluate_model\nbatch loop]
    J --> K[configure_payload\nbuild chat messages + extract correct answer]
    K --> L[generate_batch_responses\nmodel.chat · batch_size=16]
    L --> M[extract_answer_robust\n6-tier regex cascade]
    M --> N{every 10 batches?}
    N -- yes --> O[clear_gpu_memory\ntorch.cuda.empty_cache + gc.collect]
    O --> J
    N -- no --> J
    J --> P[analyse_results_by_category\nprint per-category accuracy table]
    P --> Q[show_sample_predictions\nprint mixed examples]
    Q --> R[save_results\nCSV + JSON to results/nemo/]
    R --> S[del model · clear_gpu_memory]
```

---

# Configuration

All parameters are encapsulated in `MistralBenchmarkConfig`, a validated dataclass. The notebook overrides three defaults: `output_prefix` → `"mistral_nemo"`, `batch_size` → `16`, and `max_num_seqs` → `128`.

| Parameter | Default | Description |
|---|---|---|
| `model_name` | `mistralai/Mistral-Nemo-Instruct-2407` | HuggingFace model ID |
| `batch_size` | `8` | Questions per `.chat()` call |
| `test_file` | `./data/test.jsonl` | Path to ITALIC test set |
| `max_length` | `8192` | `max_model_len` for vLLM |
| `max_new_tokens` | `350` | Token budget per response |
| `max_eval_samples` | `None` | Uniform subsample if set |
| `system_message` | `Sei un assistente utile.` | Italian system prompt |
| `gpu_memory_utilization` | `0.85` | Fraction of VRAM allocated to vLLM |
| `max_num_seqs` | `64` | Max concurrent vLLM sequences |

The `HF_TOKEN` required to download the gated model is loaded from a `.env` file via `python-dotenv`.

---

# Dataset — ITALIC

ITALIC (*Italian Intelligence Challenge*) is a 10,000-question multiple-choice benchmark derived entirely from **native Italian public examination materials** — not translated from English. It was published at NAACL 2025 by Seveso et al. [1].

| Property | Value |
|---|---|
| Total questions | 10,000 |
| Format | Zero-shot multiple-choice (3–5 options) |
| Language | Italian (native) |
| Macro-categories | 2 |
| Fine-grained categories | 12 |
| Licence | MIT |

**Culture & Commonsense (7 domains):** Art History, Civic Education, Current Events, Geography, History, Literature, Tourism.

**Language Capability (5 domains):** Lexicon, Morphology, Orthography, Synonyms & Antonyms, Syntax.

Each JSONL record carries: `question`, `options` (list of `{letter: text}` dicts), `answer` (correct letter), `category`, and `macro_category`.

---

# Model Loading

The model is loaded via **vLLM** [2], not the HuggingFace `transformers` `generate()` API:

```python
self.model = LLM(
    model="mistralai/Mistral-Nemo-Instruct-2407",
    tensor_parallel_size=1,       # single GPU
    max_model_len=8192,
    gpu_memory_utilization=0.85,
    max_num_seqs=128,             # overridden from default 64 in notebook
    enforce_eager=False,          # CUDA graph capture enabled
    trust_remote_code=True,
)
```

**Precision:** vLLM defaults to `bfloat16`; this is confirmed in the saved summary JSON (`"precision": "bfloat16"`). **No quantisation is applied** — the model runs at full bfloat16 weight precision. This is intentional: the benchmark is a baseline measurement, and quantisation would introduce an uncontrolled variable.

Decoding is fully **greedy** (`temperature=0.0`), making all runs deterministic and reproducible.

---

# Prompt Construction

The prompt follows a fully Italian zero-shot template. No few-shot examples are provided.

**System turn:**
```
Sei un assistente utile.
```

**User turn:**
```
Rispondi alla seguente domanda a scelta multipla sull'argomento '{category}'.
La tua risposta deve essere nel seguente formato: 'LETTERA' (senza virgolette)
dove LETTERA è una tra {letters}. Scrivi solo la lettera corrispondente alla tua
risposta senza spiegazioni.

{question}

A) ...
B) ...
...

Risposta:
```

The trailing `Risposta:` acts as a completion cue, eliciting a single-letter reply. vLLM's `.chat()` method is used, which applies Mistral's `[INST]…[/INST]` chat template automatically — ensuring the model receives a properly formatted instruct prompt without manual tokenisation.

---

# Answer Extraction

Raw model outputs are parsed by `extract_answer_robust`, a deterministic six-tier regex cascade. An LLM-as-judge approach was explicitly considered and rejected as slower and less predictable [4].

| Priority | Pattern | Example match |
|---|---|---|
| 1 | `\b([ABCDE])\)` | `A)` |
| 2 | `\b([ABCDE])\.` | `B.` |
| 3 | `risposta[:\s]*([ABCDE])` | `risposta: C` |
| 4 | `lettera[:\s]*([ABCDE])` | `lettera: D` |
| 5 | `opzione[:\s]*([ABCDE])` | `opzione: A` |
| 6 | `\b([ABCDE])\b` | standalone `B` |
| Fallback | linear scan of `"ABCDE"` | first character match |

All patterns are case-insensitive. Tiers 3–5 use Italian keywords, reflecting the language of the prompt. If no letter is found, the predicted answer is `""` and the question is marked incorrect without raising an exception.

Scoring is **exact match**: `predicted_letter == correct_answer_letter`. No partial credit is awarded.

---

# Results Format

Two artefacts are written to `results/nemo/`:

| File | Contents |
|---|---|
| `mistral_nemo_results.csv` | One row per question: `index`, `question`, `category`, `correct_answer`, `predicted_answer`, `raw_response`, `is_correct` |
| `mistral_nemo_summary.json` | Run metadata (model, precision, date) + overall accuracy + per-category accuracy dict |

## Benchmark Results

| Metric | Value |
|---|---|
| Total questions | 10,000 |
| Correct | 6,928 |
| **Overall accuracy** | **69.28%** |

**Per-category breakdown (selected — 7 of 12 categories; Culture & Commonsense sub-categories art_history, civic_education, history, literature, tourism not present in committed results):**

| Category | Accuracy | Macro-category |
|---|---|---|
| current_events | 81.52% | Culture & Commonsense |
| lexicon | 80.59% | Language Capability |
| geography | 77.32% | Culture & Commonsense |
| synonyms_and_antonyms | 76.83% | Language Capability |
| orthography | 55.82% | Language Capability |
| syntax | 54.68% | Language Capability |
| morphology | 52.14% | Language Capability |

The model performs markedly better on culture and commonsense tasks than on language capability tasks — a pattern consistent with the ITALIC paper's observation that models generally find morphology and syntax more challenging than factual recall.

---

# Key Design Decisions

**vLLM over HuggingFace `generate`.** vLLM's PagedAttention and continuous batching deliver substantially higher throughput on a single GPU, making it practical to evaluate 10,000 questions in a single run.

**No quantisation.** Full bfloat16 precision is maintained to ensure results are directly comparable to published baselines and to avoid any accuracy degradation from quantisation artefacts.

**Greedy decoding.** `temperature=0.0` ensures that all runs are deterministic, enabling exact replication without needing to average over multiple samples.

**Italian-aware regex cascade.** The answer parser explicitly includes Italian keywords (`risposta`, `lettera`, `opzione`) at higher priority tiers, reducing false-negative extraction on Italian free-text responses that paraphrase the answer rather than stating the letter directly.

**Baseline-only role.** No fine-tuning is performed on Mistral NeMo within this project. The repository exists solely to establish a validated control score. The model's native multilingual design and Tekken tokeniser make it a strong counterpoint to the Italian-specialised Llama 3.1 8B Ita baseline.

---

# References

1. Andrea Seveso, Daniele Potertì, Edoardo Federici, Mario Mezzanzanica, and Fabio Mercorio. "ITALIC: An Italian Culture-Aware Natural Language Benchmark." *Proceedings of NAACL 2025*, pages 1469–1478. https://aclanthology.org/2025.naacl-long.68/

2. Woosuk Kwon et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." *SOSP 2023*. https://arxiv.org/abs/2309.06180

3. Mistral AI. "Mistral NeMo." Blog post, 18 July 2024. https://mistral.ai/news/mistral-nemo

4. Maruf Bepary. "Exploring Modern Reasoning-Enabled Large Language Models for Language Understanding." MSc Artificial Intelligence Individual Project (7CCSMPRJ), King's College London, 2026. https://www.maruf-bepary.com/projects/alignment-in-large-language-models/report
