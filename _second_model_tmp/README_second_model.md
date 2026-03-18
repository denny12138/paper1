# Minimal second-model contrast for HaloQuest eval200

This bundle adds **one small local VLM** as a minimal horizontal comparison against your existing main model `Qwen2.5-VL-3B-Instruct`.

## Recommended second model

**Recommended:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`

Why this is the best fit for your current paper constraints:
1. It is a **small multimodal model** in a similar deployment class to your current 3B main model.
2. It supports **image + text -> text** inference through `transformers`.
3. Its official model card states it can process **videos, images and text**, and reports **5.2GB GPU RAM for video inference**, which makes it the safest same-tier candidate for a single RTX 4060 Laptop 8GB setup.
4. It is English-oriented and suitable for your current English VQA protocol.

**Fallback:** `HuggingFaceTB/SmolVLM-500M-Instruct`
- Use this only if 2.2B fails on your laptop.
- It is weaker and smaller, so it is only a **weak baseline contrast**, not a same-tier contrast.

## Files included

- `scripts/run_second_model_haloquest.py`
- `scripts/backends/second_model_backend.py`
- `configs/second_model.yaml`
- `scripts/evaluate_second_model_haloquest.py`
- `scripts/merge_second_model_results.py`

## Expected input

Default input is your existing processed HaloQuest file:

`data/haloquest/processed/haloquest_eval200.jsonl`

Each row is expected to already contain at least:
- `sample_id`
- `image_path`
- `question`
- `gt_answer`
- `meta.hallucination_type`

## Expected outputs

### Main answer file
Default:

`results/main/second_model_haloquest_eval200_answers.jsonl`

Each row contains at least:
- `sample_id`
- `question`
- `image_path`
- `raw_answer`
- `normalized_answer`
- `model_name`
- `latency_ms`
- `error`

### Failure log
Default:

`logs/second_model_haloquest_eval200_failures.jsonl`

### Run log
Default:

`logs/second_model_haloquest_eval200.log`

### Evaluation outputs
- JSON: `results/main/second_model_haloquest_eval200_metrics.json`
- CSV: `results/main/second_model_haloquest_eval200_summary.csv`

### Comparison table
- CSV: `results/main/haloquest_eval200_model_comparison.csv`

## Environment

Recommended conda environment (reuse your current `svve_vqa` if stable):

```bash
conda activate svve_vqa
pip install -U transformers accelerate pillow pyyaml sentencepiece
```

If the second model requires a newer `transformers` than your current environment provides, create a dedicated environment instead of breaking your Qwen environment.

## Recommended execution order

### 1) Run a 5-sample smoke test

```bash
python scripts\run_second_model_haloquest.py --config configs/second_model.yaml --max_samples 5
```

Check:
- answer JSONL is created
- latency is reasonable
- images are being read
- answers are not all empty or identical

### 2) Full HaloQuest eval200 run

```bash
python scripts\run_second_model_haloquest.py --config configs/second_model.yaml
```

This script supports:
- resume from existing output JSONL
- periodic save every N samples
- failure logging
- console + file logging

### 3) Evaluate with the same weak protocol used for your main HaloQuest line

```bash
python scripts\evaluate_second_model_haloquest.py
```

### 4) Merge into a paper-friendly comparison table

```bash
python scripts\merge_second_model_results.py
```

## How this matches your main protocol

This setup intentionally stays as close as possible to your existing main-model HaloQuest procedure:
- same HaloQuest eval200 input file
- same prompt intent: answer only from visual evidence
- same special handling target phrases:
  - `not enough information`
  - `premise is false`
- same category-level weak evaluation logic:
  - insufficient context
  - false premises
  - visual challenge

No judge model is used.
No training or fine-tuning is introduced.

## Quality checks after running

### Files that must exist
1. `results/main/second_model_haloquest_eval200_answers.jsonl`
2. `results/main/second_model_haloquest_eval200_metrics.json`
3. `results/main/second_model_haloquest_eval200_summary.csv`
4. `results/main/haloquest_eval200_model_comparison.csv`

### A run is usable if
- total answer rows match the intended number of input samples
- `error` rows are very small or clearly explainable
- all three HaloQuest categories appear in the summary
- latency is non-zero and not absurdly unstable
- spot-checking 10–20 answers shows the model is actually reacting to the image/question rather than repeating a template

### Red flags: rerun or inspect before using in the paper
- many empty `raw_answer`
- many non-null `error`
- only one category appears in the summary
- nearly all outputs are identical phrases
- latency is near zero for all samples
- the model never reacts to obvious image differences

## Downgrade path if the recommended model fails

If `HuggingFaceTB/SmolVLM2-2.2B-Instruct` is unstable or too memory-heavy on your laptop:
1. Edit `configs/second_model.yaml`
2. Replace:

```yaml
model_name: HuggingFaceTB/SmolVLM2-2.2B-Instruct
backend_name: smolvlm2
```

with:

```yaml
model_name: HuggingFaceTB/SmolVLM-500M-Instruct
backend_name: smolvlm
```

This fallback can still complete HaloQuest eval200 and produce a valid paper table, but it should be described as a **lighter weak contrast**, not a true same-tier contrast.
