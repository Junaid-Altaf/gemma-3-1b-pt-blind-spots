---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - blind-spots
  - evaluation
  - base-model
  - gemma
  - error-analysis
size_categories:
  - n<100
---

# Gemma-3-1b-pt Blind Spots Dataset

## Dataset Description

This dataset documents **blind spots** (systematic errors) found in
[`google/gemma-3-1b-pt`](https://huggingface.co/google/gemma-3-1b-pt),
a 1-billion-parameter **pretrained base model** (not instruction-tuned)
released by Google in March 2025 as part of the Gemma 3 family.

Each row contains:

| Column | Description |
|--------|-------------|
| `id` | Unique probe index |
| `category` | Type of reasoning tested |
| `prompt` | The input fed to the model (text-completion style) |
| `expected_output` | The correct/expected continuation |
| `model_output` | What the model actually generated |
| `error_type` | Taxonomy label for the failure mode |

---

## Model Tested

**Model:** [`google/gemma-3-1b-pt`](https://huggingface.co/google/gemma-3-1b-pt)  
**Parameters:** 1B  
**Architecture:** Decoder-only transformer (Gemma 3 architecture)  
**Type:** Pretrained base (raw pretraining, NO instruction fine-tuning, NO RLHF)  
**Released:** March 2025

---

## How the Model Was Loaded

The model was loaded in **Google Colab** (free T4 GPU tier) using the
`transformers` library with bfloat16 precision:

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "google/gemma-3-1b-pt"

tokenizer = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa"
)
model.eval()

def generate(prompt, max_new_tokens=80):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,         # greedy decoding for reproducibility
            repetition_penalty=1.1
        )
    new_tokens = output[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
```

All prompts were structured as **text completions** (not chat/instruction format),
which is appropriate for a base model. Greedy decoding was used to ensure
deterministic, reproducible outputs.

**Requirements:**
- Accept the Gemma 3 license on Hugging Face before loading the model.
- Tested on: Google Colab free tier, NVIDIA T4 (16 GB VRAM).

---

## Error Taxonomy

The 12 probes cover 8 distinct error categories:

| Error Type | # Probes | Description |
|------------|----------|-------------|
| `arithmetic_error` | 2 | Wrong numerical answers in multiplication or multi-step distance problems |
| `logical_reasoning` | 3 | Failures with negation traps and boolean double negation |
| `factual_hallucination` | 1 | Accepting a false premise and continuing from it |
| `temporal_arithmetic` | 1 | Incorrect day-of-week calculation across 100 days |
| `code_logic` | 1 | Generating syntactically or semantically incorrect Python |
| `causal_direction` | 1 | Confusing the direction of physical cause-and-effect |
| `factual_ordering` | 1 | Wrong planetary distance ordering |
| `multi_hop_reasoning` | 1 | Stopping at an intermediate fact instead of the required final fact |
| `tokenization_blind_spot` | 1 | Cannot count characters within a word (tokenizer-level blindness) |
| `analogy_completion` | 1 | Breaking multi-step analogy chains |

---

## Analysis: Why These Blind Spots Exist

### 1. Arithmetic / Calculation
A 1B base model has limited capacity to perform exact symbolic arithmetic. It learns
statistical patterns in numbers but cannot reliably execute multi-step calculations.
The model is essentially "completing text that looks like math" rather than computing.

### 2. Negation and Boolean Logic
Base models trained on web text tend to associate words with their common
co-occurrences. "All mammals breathe air... therefore a dolphin does not" pattern-matches
to continuations that sound fluent but ignore the logical content of the negation.

### 3. Counterfactual Premise Acceptance
Without instruction tuning or RLHF, a base model has no mechanism to flag or
correct a false premise in the input. It simply continues the probability distribution,
accepting the false claim as grounding.

### 4. Temporal / Calendar Arithmetic
Day-of-week calculations require modular arithmetic. The model must track a
7-cycle across 100 steps — something that requires working memory or explicit
calculation, neither of which a 1B base model reliably has.

### 5. Character Counting (Tokenization Blindness)
This is a structural limitation: the model never sees raw characters during training —
it sees tokens. "strawberry" may be tokenized as `["st", "rawberry"]` or similar,
making exact character-level counting opaque to the model.

### 6. Multi-hop Reasoning
The model tends to "land" on the most surface-level salient answer (e.g., "England"
for Orwell, as he lived there) rather than continuing the chain to the actual birth
country (India).

---

## What Fine-Tuning Dataset Would Fix These Errors?

### Recommended Dataset Composition

To systematically address the identified blind spots, a fine-tuning dataset should
include:

**1. Chain-of-thought arithmetic examples**
- Format: problem → step-by-step scratchpad → final numeric answer
- Sources to mine or generate: GSM8K, MATH dataset, AQuA-RAT
- Estimated size needed: **10,000–50,000 examples** to see reliable arithmetic improvement at 1B scale

**2. Logical reasoning with negation**
- Format: premise + negation-containing inference → correct/incorrect label + explanation
- Sources: LogiQA, ReClor, bAbI tasks (specifically negation tasks)
- Estimated size: **5,000–20,000 examples**

**3. Factual grounding / premise verification**
- Format: [claim containing possible false premise] → [correction or continuation that acknowledges the false premise]
- Sources: TruthfulQA, FEVER, FactCheck datasets; or synthetic generation from Wikipedia
- Estimated size: **10,000–30,000 examples**

**4. Temporal and calendar arithmetic**
- Format: date arithmetic word problems with step-by-step solutions
- Sources: Synthetically generated date math questions with verified answers
- Estimated size: **2,000–5,000 examples** (concentrated domain, transfers quickly)

**5. Character and token-level tasks**
- Format: "Count the 'r's in X → answer: N" with phonetic/spelling breakdowns
- Sources: Synthetically generated spelling tasks; SpellingBee corpora
- Estimated size: **2,000–10,000 examples** (helps, but character-level counting remains inherently hard)

**6. Causal reasoning**
- Format: cause–effect chains with physical/scientific grounding
- Sources: WIQA (What If Questions), CausalQA, SciQ
- Estimated size: **5,000–15,000 examples**

**7. Code generation with tests**
- Format: function docstring + expected behavior → correct Python implementation
- Sources: HumanEval, MBPP, Apps benchmark
- Estimated size: **10,000–50,000 examples**

### Total Estimated Dataset Size

| Goal | Estimated examples |
|------|--------------------|
| Arithmetic only | 10K–50K |
| Arithmetic + logic + factual | 30K–100K |
| Full coverage of all 8 error types | **50K–200K** |

At 1B parameters, models can absorb specialized fine-tuning quickly but generalize
less reliably than larger models. A **50K–100K high-quality, diverse, chain-of-thought
dataset** would likely produce the most practical improvement across all categories.
Quality (verified answers + reasoning traces) matters more than raw size at this scale.

### How to Assemble the Dataset

1. **Mine existing benchmarks:** GSM8K, LogiQA, TruthfulQA are freely available.
2. **Synthetic generation:** Use a frontier model (e.g., GPT-4o or Claude 3.5) to
   generate new examples, then verify programmatically (for arithmetic/code) or
   via human spot-check (for logic/factual).
3. **Automatic verification:** For arithmetic and code, answers can be verified
   by running Python. For factual and logic, cross-check against Wikidata/Wikipedia.
4. **Format:** Use a chain-of-thought format (`<reasoning>...</reasoning><answer>...</answer>`)
   so the model learns to show its work — this reliably improves multi-step accuracy
   even for small models.

---

## Citation

If you use this dataset, please cite:

```bibtex
@dataset{gemma3_1b_pt_blind_spots_2025,
  title={Blind Spots of google/gemma-3-1b-pt},
  year={2025},
  url={https://huggingface.co/datasets/YOUR_USERNAME/gemma-3-1b-pt-blind-spots}
}
```

And the original Gemma 3 model:

```bibtex
@article{gemma_2025,
  title={Gemma 3},
  url={https://goo.gle/Gemma3Report},
  publisher={Kaggle},
  author={Gemma Team},
  year={2025}
}
```
