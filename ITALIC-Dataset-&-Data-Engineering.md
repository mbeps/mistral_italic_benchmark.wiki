# Overview

This repository (`mistral_italic_benchmark-main`) benchmarks **Mistral NeMo 12B** on the ITALIC dataset — a native Italian multiple-choice benchmark for measuring cultural alignment and language proficiency in large language models. The work forms part of an MSc AI research project investigating cultural alignment across multilingual LLMs.

- **Model:** `mistralai/Mistral-Nemo-Instruct-2407` (12B parameters)
- **Inference engine:** vLLM (batched, deterministic)
- **Role in the project:** Baseline comparison model — no fine-tuning was performed on Mistral NeMo. Results establish the out-of-the-box cultural alignment capability of a general-purpose multilingual model.
- **Scope:** Zero-shot evaluation only; no LoRA or QLoRA adapter support is present in this repository.

The repository is intentionally lean: it implements a single evaluation path (no reasoning mode, no adapter merging), making it the simplest of the four benchmarking repositories in the project.

---

# The ITALIC Dataset

## Identity

| Property           | Value                                                       |
| ------------------ | ----------------------------------------------------------- |
| Full name          | ITALIC: An Italian Culture-Aware Natural Language Benchmark |
| Venue              | NAACL 2025 (Long Papers), pages 1469–1478                   |
| Authors            | Seveso, Potertì, Federici, Mezzanzanica, Mercorio           |
| DOI                | `10.18653/v1/2025.naacl-long.68`                            |
| HuggingFace source | `FBK-MT/ITALIC` (gated — HF token required)                 |
| Licence            | MIT                                                         |
| Total questions    | 10,000                                                      |
| Question type      | Single-answer multiple-choice (3–4 options)                 |
| Language           | Italian (native materials, not translated)                  |

## Design Rationale

ITALIC was constructed from authentic Italian public examination materials. Questions are not translated from English, which makes the dataset a genuine probe of Italian cultural and linguistic competence rather than a proxy measure inflated by cross-lingual transfer. This design choice is central to the research context: a model can score well on translated Italian benchmarks simply by having strong English knowledge, whereas ITALIC surfaces gaps specific to Italian cultural grounding.

## Categories

| Macro-category            | Category (`category` field) | Approx. questions |
| ------------------------- | --------------------------- | ----------------- |
| `culture and commonsense` | `art_history`               | 980               |
| `culture and commonsense` | `civic_education`           | 973               |
| `culture and commonsense` | `current_events`            | 92                |
| `culture and commonsense` | `geography`                 | 979               |
| `culture and commonsense` | `history`                   | 978               |
| `culture and commonsense` | `literature`                | 984               |
| `culture and commonsense` | `tourism`                   | 980               |
| `language capability`     | `lexicon`                   | 979               |
| `language capability`     | `morphology`                | 140               |
| `language capability`     | `orthography`               | 971               |
| `language capability`     | `synonyms_and_antonyms`     | 971               |
| `language capability`     | `syntax`                    | 973               |

7 culture/commonsense categories + 5 language capability categories = **12 categories total**.

## JSONL Schema

Each line in `data/test.jsonl` is a self-contained JSON object:

| Field            | Type         | Description                                                         |
| ---------------- | ------------ | ------------------------------------------------------------------- |
| `question`       | `string`     | Question text in Italian                                            |
| `options`        | `list[dict]` | Each dict maps one letter key to answer text, e.g. `[{"A": "..."}]` |
| `answer`         | `string`     | Correct letter (`"A"`, `"B"`, `"C"`, or `"D"`)                      |
| `category`       | `string`     | Fine-grained category label                                         |
| `macro_category` | `string`     | One of two top-level groupings                                      |

**Example record:**

```json
{
  "question": "Come si chiamava il periodico, pubblicato dal 1764 al 1766, principale strumento di diffusione del pensiero illuminista in Italia?",
  "options": [{"A": "Athenaeum"}, {"B": "L'Asino"}, {"C": "Il Caffè"}, {"D": "L'Arcadia"}],
  "answer": "C",
  "category": "literature",
  "macro_category": "culture and commonsense"
}
```

---

# Data Engineering Pipeline

## Pipeline Diagram

```mermaid
flowchart TD
    A[data/test.jsonl] -->|load_jsonl| B[List of dicts\n10,000 questions]
    B -->|max_eval_samples set?| C{Subsetting\nrequired?}
    C -- No --> D[Full dataset\n10,000 questions]
    C -- Yes --> E[create_uniform_subset\nrandom.seed=42\nbalanced across 12 categories]
    D --> F[Batch construction\nbatch_size=8 default]
    E --> F
    F -->|configure_payload| G[Chat message list\nsystem + user turn\ncategory embedded in prompt]
    G -->|vLLM LLM.chat\ntemperature=0.0\nmax_tokens=350| H[Raw model outputs]
    H -->|extract_answer_robust\nregex priority chain| I[Predicted letter\nA / B / C / D or empty]
    I -->|compare vs correct_answer| J[Per-question result dict\nis_correct bool]
    J -->|accumulate| K[category_stats\nCorrect + Total per category]
    J --> L[results list]
    L -->|pd.DataFrame.to_csv| M[output_prefix_results.csv]
    K --> N[summary dict\naccuracy + per-category breakdown]
    N -->|json.dump| O[output_prefix_summary.json]
```

## Step-by-step Description

### Step 1 — Data Loading

```python
@staticmethod
def load_jsonl(file_path: str) -> list:
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
```

Raw JSONL is parsed line-by-line with no preprocessing. The default path is `./data/test.jsonl`, configurable via `MistralBenchmarkConfig.test_file`.

### Step 2 — Category-balanced Sampling

When `max_eval_samples` is set, `create_uniform_subset()` performs stratified sampling:

1. Groups questions by `category` using `collections.defaultdict`.
2. Computes `base_samples_per_category = n_samples // n_categories`.
3. Distributes any remainder (one extra sample) to the first categories in alphabetical order.
4. Calls `random.sample()` per category; `random.seed(42)` is set explicitly before sampling.
5. Shuffles the combined list before returning.

For the published benchmark run, `max_eval_samples` is `null` (all 10,000 questions used).

### Step 3 — Prompt Construction

`configure_payload()` constructs a two-turn chat payload. The category label is embedded in the user turn, which distinguishes this prompt from the Llama benchmark prompt template:

```
System:
  Sei un assistente utile.

User:
  Rispondi alla seguente domanda a scelta multipla sull'argomento '{topic}'.
  La tua risposta deve essere nel seguente formato: 'LETTERA' (senza virgolette)
  dove LETTERA è una tra {letters}. Scrivi solo la lettera corrispondente alla
  tua risposta senza spiegazioni.

  {question}

  A) {option_a}
  B) {option_b}
  ...

  Risposta:
```

Options are formatted as `A) text`, `B) text`, etc. The `letters` string is the concatenation of all option keys for the question (e.g., `"ABCD"` for 4-choice, `"ABC"` for 3-choice).

### Step 4 — vLLM Batched Inference

The model is loaded once via `vllm.LLM` and reused across all batches:

```python
self.model = LLM(
    model=self.config.model_name,
    tensor_parallel_size=1,
    max_model_len=8192,
    gpu_memory_utilization=0.85,
    max_num_seqs=64,
    enforce_eager=False,
    trust_remote_code=True,
)

self.sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=350,
    skip_special_tokens=True,
)
```

Batches of `batch_size` chat message lists are passed to `model.chat()`. Generation is fully deterministic (`temperature=0.0`). GPU memory is cleared every 10 batches via `torch.cuda.empty_cache()`.

### Step 5 — Answer Extraction

`extract_answer_robust()` applies regex patterns in descending priority order:

| Priority | Pattern                   | Example match              |
| -------- | ------------------------- | -------------------------- |
| 1        | `\b([ABCDE])\)`           | `A)`                       |
| 2        | `\b([ABCDE])\.`           | `A.`                       |
| 3        | `risposta[:\s]*([ABCDE])` | `risposta: A`              |
| 4        | `lettera[:\s]*([ABCDE])`  | `lettera A`                |
| 5        | `opzione[:\s]*([ABCDE])`  | `opzione: C`               |
| 6        | `\b([ABCDE])\b`           | standalone `B`             |
| 7        | Fallback scan             | first of `ABCDE` in output |

Returns uppercase letter string; returns `""` if no match is found (scored as incorrect).

### Step 6 — Evaluation Accumulation

For each question result:

```python
result = {
    "index": int,
    "question": str,
    "category": str,
    "correct_answer": str,   # e.g. "C"
    "predicted_answer": str, # e.g. "C" or ""
    "raw_response": str,     # full model output text
    "is_correct": bool,
}
```

`category_stats[category]["correct"]` and `["total"]` are incremented in-place. Overall accuracy is computed as `correct / total`.

> **Note:** `macro_category` is not stored in the result record for this repository, unlike the Llama benchmark which preserves it. Category-level aggregation uses only the fine-grained `category` field.

### Step 7 — Results Persistence

Two output files are written to the working directory (by default, the repository root or the location from which the notebook is executed):

| File                           | Format | Contents                                                 |
| ------------------------------ | ------ | -------------------------------------------------------- |
| `{output_prefix}_results.csv`  | CSV    | Full per-question DataFrame                              |
| `{output_prefix}_summary.json` | JSON   | Model metadata, config, accuracy, per-category breakdown |

The default `output_prefix` for `mistralai/Mistral-Nemo-Instruct-2407` is `mistral_nemo_instruct_2407_vllm`.

Published results are stored under `results/nemo/`:
- `results/nemo/mistral_nemo_results.csv`
- `results/nemo/mistral_nemo_summary.json`

---

# Configuration

## `MistralBenchmarkConfig` Parameters

| Parameter                | Default                                  | Description                                                               |
| ------------------------ | ---------------------------------------- | ------------------------------------------------------------------------- |
| `model_name`             | `"mistralai/Mistral-Nemo-Instruct-2407"` | HuggingFace model identifier                                              |
| `test_file`              | `"./data/test.jsonl"`                    | Path to ITALIC JSONL test file                                            |
| `batch_size`             | `8`                                      | Number of prompts per vLLM batch (published run used `16`)                |
| `max_length`             | `8192`                                   | Maximum context length passed to vLLM (`max_model_len`)                   |
| `max_new_tokens`         | `350`                                    | Maximum tokens to generate per question                                   |
| `max_eval_samples`       | `None`                                   | If set, subsample this many questions (balanced per category)             |
| `system_message`         | `"Sei un assistente utile."`             | System prompt for all questions                                           |
| `gpu_memory_utilization` | `0.85`                                   | Fraction of GPU VRAM reserved for vLLM (published run used `0.85`)        |
| `max_num_seqs`           | `64`                                     | Maximum concurrent sequences in vLLM scheduler (published run used `128`) |
| `output_prefix`          | Auto-derived                             | Prefix for output file names                                              |

## vLLM `SamplingParams` (fixed)

| Parameter             | Value                          |
| --------------------- | ------------------------------ |
| `temperature`         | `0.0` (greedy / deterministic) |
| `max_tokens`          | `350`                          |
| `skip_special_tokens` | `True`                         |

## Hardware Requirements

- CUDA-capable GPU (CUDA availability is asserted at initialisation; benchmark will not run on CPU)
- Recommended: ≥16 GB VRAM for 12B model with `gpu_memory_utilization=0.85`
- The `enforce_eager=False` flag enables vLLM's CUDA graph optimisation by default

## Environment Variables

A `.env` file at the repository root must supply:

```
HF_TOKEN=<your_huggingface_token>
```

This is required because `FBK-MT/ITALIC` is a gated HuggingFace dataset. The token is loaded at initialisation via `python-dotenv`.

---

# Results

## Overall Accuracy

| Metric                           | Value      |
| -------------------------------- | ---------- |
| **3-run average (validated)**    | **68.68%** |
| Single-run result (results JSON) | 69.28%     |
| Total questions evaluated        | 10,000     |
| Evaluation type                  | Zero-shot  |

The 3-run average of **68.68%** is the validated figure used for cross-model comparison in the project report, as it controls for variance from hardware and batch scheduling. The single-run figure of **69.28%** (6,928 correct out of 10,000) is recorded in `results/nemo/mistral_nemo_summary.json`.

## Per-category Breakdown

Results are ordered from highest to lowest accuracy (3-run average):

| Category                | Macro-category          | Accuracy | Correct | Total |
| ----------------------- | ----------------------- | -------- | ------- | ----- |
| `current_events`        | culture and commonsense | 81.52%   | 75      | 92    |
| `lexicon`               | language capability     | 80.59%   | 789     | 979   |
| `geography`             | culture and commonsense | 77.32%   | 757     | 979   |
| `synonyms_and_antonyms` | language capability     | 76.83%   | 746     | 971   |
| `history`               | culture and commonsense | 74.95%   | 733     | 978   |
| `civic_education`       | culture and commonsense | 70.09%   | 682     | 973   |
| `literature`            | culture and commonsense | 69.92%   | 688     | 984   |
| `art_history`           | culture and commonsense | 67.04%   | 657     | 980   |
| `tourism`               | culture and commonsense | 66.73%   | 654     | 980   |
| `orthography`           | language capability     | 55.82%   | 542     | 971   |
| `syntax`                | language capability     | 54.68%   | 532     | 973   |
| `morphology`            | language capability     | 52.14%   | 73      | 140   |

> All Correct/Total counts and per-category accuracy percentages are from the single-run results JSON (`results/nemo/mistral_nemo_summary.json`). The 3-run validated figure (68.68%) is the overall accuracy reported in the project report; per-category 3-run breakdowns are not separately recorded.

## Key Observations

- **Language capability is the weakest macro-category.** Three of the four lowest-scoring categories (`orthography`, `syntax`, `morphology`) are language capability categories. This indicates that Mistral NeMo, despite being multilingual, lacks fine-grained Italian morphosyntactic competence.
- **`morphology` has the smallest sample size (140 questions)**, which makes its accuracy figure (52.14%) less stable; near-random performance suggests limited morphological knowledge.
- **`current_events` scores highest (81.52%)** but has only 92 questions — the smallest category by sample count among culture/commonsense categories — so this result should be interpreted with caution.
- **Cross-model position:** Mistral NeMo achieves the **lowest overall accuracy** of the four models evaluated in this project. For reference, the other validated baselines are: Llama 3.1 8B ITA (70.29%), Qwen3 8B (varies by variant), and Magistral Small (75.97%). No fine-tuned variant of Mistral NeMo was evaluated.

---

# References

1. Seveso, A., Potertì, D., Federici, E., Mezzanzanica, M., & Mercorio, F. (2025). ITALIC: An Italian Culture-Aware Natural Language Benchmark. In *Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pages 1469–1478. DOI: [10.18653/v1/2025.naacl-long.68](https://doi.org/10.18653/v1/2025.naacl-long.68)

2. Mistral AI. (2024). Mistral NeMo. Model card: `mistralai/Mistral-Nemo-Instruct-2407`. Retrieved from [https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407)

3. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. In *Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles*. GitHub: [https://github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)

4. Bepary, M. (2025). *Alignment in Large Language Models* (MSc project report). Retrieved from [https://www.maruf-bepary.com/projects/alignment-in-large-language-models/report](https://www.maruf-bepary.com/projects/alignment-in-large-language-models/report)

5. FBK-MT. (2025). ITALIC dataset. HuggingFace Hub. Retrieved from [https://huggingface.co/datasets/FBK-MT/ITALIC](https://huggingface.co/datasets/FBK-MT/ITALIC)
