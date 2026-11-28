# MnemonicForge

Experiments combining brain-inspired memory, salient-token mnemonic keys, and
taxonomy-enriched language-model fine-tuning.

## Research direction: brain-inspired memory, significant tokens, and taxonomy

This extension explores a combined fine-tuning design with three connected parts:

- **Brain-inspired memory organization:** use recall, evidence retrieval, derivation,
  and abstention as explicit behaviors, with repeated exposure through replay.
  This is a functional analogy, not a biological brain simulation or a claim that
  the model reproduces brain structure.
- **Most significant tokens as mnemonic keys:** associate records with salient
  content to support later lookup. The current prototype uses the highest TF-IDF
  question word, preserves key collisions, and retains source provenance. Learned
  model-token salience and its training objective remain future work.
- **Taxonomy enrichment:** use versioned domain/topic labels and boundaries to
  organize evidence and eventually condition fine-tuning and retrieval. The
  annotation tools exist; generated labels require review before training.

The intended flow is source record → reviewed taxonomy → salient mnemonic key →
structured memory supervision → LoRA fine-tuning with separately counted replay.
The active baseline recipe currently trains the structured QA behaviors only;
the production daily baseline keeps its original inputs. A separate opt-in experiment now injects frozen TF-IDF mnemonic keys and unverified lexical taxonomy candidates into prompts. No auxiliary loss or learned token salience is implemented.
The Qwen LoRA experiment is separate from the repository's DeepSeek architecture.

A meaningful next comparison is the same baseline versus mnemonic enrichment,
taxonomy enrichment, and both combined, holding source splits, training budget,
and evaluation prompts fixed. Measure answer correctness, evidence fidelity,
abstention, retrieval recall, and retention after subsequent training days.

Local validation: 100,000 prepared real QA training records plus 256 development
and 256 reserved test records passed saved uniqueness and split-group checks.
Checkpoint recovery matched an uninterrupted three-update run exactly in adapter
weights and training losses. These checks establish data and resume integrity;
they do not establish that the combined research design improves learning.

## Run locally

Requires Python, PyTorch, Transformers, PEFT, jsonschema, and pyarrow for real-data
preparation. Supply a local Qwen2.5-Coder-0.5B-Instruct snapshot.

```bash
python -m unittest discover -s memory -p 'test_*.py'
python -m unittest discover -s taxonomy -p 'test_*.py'
python memory/prepare_real.py --model /path/to/local/model
python memory/daily.py run --model /path/to/local/model --checkpoint-every 50
python memory/daily.py status
python memory/mnemonic.py build --output outputs/memory/mnemonic-v1.sqlite3
python memory/mnemonic.py lookup --index outputs/memory/mnemonic-v1.sqlite3 zirconium
```

The daily runner defaults to CPU and runs one curriculum day per invocation.
No recurring scheduler is installed. Model weights, corpus shards, local context,
and runtime outputs are excluded. Local validation reports are not bundled here;
regenerate experiments before treating reported local results as reproduced.

## Provenance

Developed in a checkout of
[Mayankpratapsingh022/DeepSeek-from-Scratch](https://github.com/Mayankpratapsingh022/DeepSeek-from-Scratch).
This repository publishes the added memory and taxonomy experiments, not the
upstream DeepSeek architecture or its reported A100 training results.
Source dataset attribution and pinned revisions are recorded by the preparation
workflow. Preserve each dataset's applicable license and attribution requirements.

## Combined prompt experiment

`memory/enrichment.py` fits question-word document frequencies on training-source
records only. It adds mnemonic keys and at most two lexical taxonomy candidates
to inputs, never reading target answers. Candidates are explicitly unverified
hints rather than evidence. `finetune.py --enrichment /path/to/enrichment.json`
copies the frozen artifact into the adapter; generation evaluation and inference
automatically use that artifact. Existing baseline runs remain compatible.

`memory/run_comparison.py --model /path/to/model --data /path/to/prepared/data`
compares 32 baseline updates and 32 enriched updates from the same base model.
The data directory must contain `train.jsonl`, `eval.jsonl`, and `enrichment.json`.
Results go to `comparison.json` after generation evaluation. This is a smoke
comparison; reviewed taxonomy supervision, learned salience, retention measurement,
and larger four-arm ablations remain pending.
