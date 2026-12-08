# Nova Hub — 1 Million Parameter Language Model

A beginner-friendly character-level, decoder-only Transformer (GPT-style) implemented in PyTorch.

## Project contents
- `src/nova_gpt.py` — model architecture
- `train.py` — standalone training script
- `notebooks/NovaHub_Million_Parameter_Model.ipynb` — Google Colab notebook
- `prompts/claude_build_prompt.md` — prompt for extending the project
- `requirements.txt` — dependencies

## Architecture
- Embedding width: 128
- Transformer blocks: 7
- Attention heads: 4
- Context length: 128
- Feed-forward width: 512
- Character vocabulary: loaded from Tiny Shakespeare

The notebook calculates the actual trainable parameter count after model creation. With a 65-character vocabulary, this configuration has **1,418,561 trainable parameters**. The exact count varies with vocabulary size.

## Open in Google Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pritpatel872008-byte/NovaHub-Million-Parameter-Model/blob/main/notebooks/NovaHub_Million_Parameter_Model.ipynb)

Or open Colab → File → Open notebook → GitHub, then search for this repository and choose the notebook under `notebooks/`.

## Train
1. Select Runtime → Change runtime type → T4 GPU if available.
2. Run notebook cells from top to bottom.
3. Watch the train and validation loss.
4. Inspect generated text and save the checkpoint.

Free Colab GPU availability and session duration are not guaranteed. CPU mode is supported but can be slow. This is an educational experiment, not a production chatbot or a model comparable to commercial assistants.

## Local execution
```bash
pip install -r requirements.txt
python train.py
```

Dataset: Tiny Shakespeare text from the Karpathy char-rnn repository. If download fails, the training script uses a small fallback corpus. Use the dataset for learning and review its source terms before redistribution.

No training metrics are prefilled or fabricated; the notebook prints metrics from the actual run.


## Build and train your own model

Use the new [Build Your Own AI Model Colab notebook](https://colab.research.google.com/github/pritpatel872008-byte/NovaHub-Million-Parameter-Model/blob/main/notebooks/NovaHub_Build_Your_Own_AI_Model.ipynb). It lets you upload your own PyTorch .py architecture, optionally upload your own .txt training corpus, validate the forward-pass output, train from scratch, generate sample text, and download a checkpoint.

A starter architecture is available at [examples/custom_model_template.py](examples/custom_model_template.py). Your uploaded model should return logits shaped [batch, sequence, vocabulary] from forward(input_ids), and accept vocab_size and block_size in its constructor (or expose build_model(vocab_size, block_size)). Only upload Python files you wrote or have reviewed: executing a Python file can run arbitrary code.

The new notebook does not automatically start training when opened. Select a runtime, run the cells, upload your model and dataset when prompted, then start the training cell.