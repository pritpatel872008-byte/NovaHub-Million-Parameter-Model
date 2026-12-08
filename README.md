# Nova Hub — 1 Million+ Parameter Language Model

A beginner-friendly, character-level, decoder-only Transformer (GPT-style) learning project implemented in PyTorch.

## Project contents
- `src/nova_gpt.py` — starter GPT-style model architecture
- `train.py` — standalone training script
- `notebooks/NovaHub_Million_Parameter_Model.ipynb` — starter training notebook
- `notebooks/NovaHub_Build_Your_Own_AI_Model.ipynb` — upload a custom PyTorch model and optional text dataset, validate, train, generate text, and export a checkpoint
- `examples/custom_model_template.py` — starter architecture for the custom-model notebook
- `prompts/claude_build_prompt.md` — prompt for extending the project
- `requirements.txt` — dependencies

## Starter model architecture

The starter `NovaGPT` architecture uses:
- Embedding width: 128
- Transformer blocks: 7
- Attention heads: 4
- Context length: 128
- Feed-forward width: 512
- Character vocabulary: derived from the selected dataset

With a 65-character vocabulary, this configuration has **1,418,561 trainable parameters**. The actual count changes with vocabulary size. This is a 1-million-plus educational model, not an exactly 1,000,000-parameter model.

## Latest checkpoint inspection — 8 December 2026

A separately trained file named `novahub_custom_model_checkpoint.pt` was inspected outside this repository:
- PyTorch checkpoint loaded successfully on CPU with `weights_only=True`
- Recorded model class: `NovaHubMiniGPT`
- Recorded trainable parameters: **882,176**
- Vocabulary size: 52 characters
- Context length: 128
- Recorded training steps: 1,000
- Model weights, tokenizer mappings, and training history are present

**Important:** this uploaded checkpoint is a different architecture from the repository's starter `NovaGPT`. It is not currently included in this repository, and its matching `NovaHubMiniGPT` Python source file is not included here. The checkpoint's recorded loss values are training-history data, not an independent quality or intelligence evaluation. Text generation and checkpoint-based resume training still need to be tested. Do not load checkpoints from unknown sources.

See [docs/CHECKPOINT_STATUS.md](docs/CHECKPOINT_STATUS.md) for the inspection notes and current limitations.

## Open in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pritpatel872008-byte/NovaHub-Million-Parameter-Model/blob/main/notebooks/NovaHub_Million_Parameter_Model.ipynb)

For the custom upload workflow, open [Build Your Own AI Model](https://colab.research.google.com/github/pritpatel872008-byte/NovaHub-Million-Parameter-Model/blob/main/notebooks/NovaHub_Build_Your_Own_AI_Model.ipynb).

Or open Colab → File → Open notebook → GitHub, then search for this repository.

## Train the starter model

1. Select Runtime → Change runtime type → T4 GPU if available.
2. Run notebook cells from top to bottom.
3. Watch the train and validation loss.
4. Inspect generated text and save the checkpoint.

Free Colab GPU availability and session duration are not guaranteed. CPU mode is supported but can be slow.

## Train a custom model

The custom notebook lets you upload a PyTorch `.py` architecture and optionally a `.txt` training corpus, validate the forward pass, train from scratch, generate sample text, and download a checkpoint. It automatically detects and records the uploaded model and dataset filenames. The checkpoint filename is based on the model file (for example, `MyModel.py` becomes `MyModel_checkpoint.pt`). If multiple `.py` or `.txt` files are uploaded, the notebook asks which file to use instead of silently selecting the first. It also asks before overwriting an existing checkpoint.

Your uploaded model should return logits shaped `[batch, sequence, vocabulary]` from `forward(input_ids)`, and accept `vocab_size` and `block_size` in its constructor (or expose `build_model(vocab_size, block_size)`).

The notebook currently trains uploaded architectures **from scratch**. It does not yet restore a previous checkpoint or optimizer state for continuing a long-running training project. Keep the exact model source file and dataset/tokenizer configuration with every checkpoint. Only upload Python files you wrote or have reviewed: executing a Python file can run arbitrary code.

## Local execution

```bash
pip install -r requirements.txt
python train.py
```

Dataset: Tiny Shakespeare text from the Karpathy char-rnn repository. If download fails, the training script uses a small fallback corpus. Review the dataset's source terms before redistribution.

## Project status

This is an educational research prototype. Training loss alone does not establish broad language understanding, factual reliability, or production readiness. GPU access, session duration, and training time depend on the runtime provider. A one-year training plan requires checkpoint-resume support, dataset/version tracking, regular evaluation, backups, and documented experiments before long-running training begins.
