# Checkpoint inspection report

**Inspection date:** 8 December 2026  
**File inspected:** `novahub_custom_model_checkpoint.pt`  
**File size:** 3,550,455 bytes (about 3.39 MiB)

## What was verified

The checkpoint was opened with PyTorch using `torch.load(..., map_location="cpu", weights_only=True)`.

- Load test: passed
- Top-level entries: `model_state_dict`, `stoi`, `itos`, `vocab_size`, `block_size`, `model_class`, `trainable_parameters`, `training_history`
- Model class recorded in checkpoint: `NovaHubMiniGPT`
- Trainable parameter count recorded: `882,176`
- Vocabulary size: `52`
- Context length: `128`
- Model state dictionary entries: `53`
- Training-history records: present; final recorded step: `1,000`
- Tensor values inspected for NaN/Infinity: none found

The recorded final training-history values were train loss `0.580` and validation loss `0.596`. These are values stored in the checkpoint; they have not been independently reproduced.

## What this does not prove

- It does not prove that generated answers are useful, factual, or coherent.
- Text generation from this checkpoint has not yet been tested.
- A successful weight load does not by itself prove that the original architecture source can be reconstructed.
- This checkpoint has **882,176** recorded trainable parameters, so it is below the 1,000,000 target by 117,824 parameters.
- The checkpoint does not contain an optimizer state. The current custom-model notebook also trains from scratch and does not resume a prior run.
- The repository starter model, `NovaGPT`, is a separate architecture. Do not try to load this checkpoint into it unless the architecture and tensor shapes are made compatible.

## Required before long-running training

1. Preserve the checkpoint as an immutable backup.
2. Preserve the exact Python source used to define `NovaHubMiniGPT`.
3. Preserve the exact dataset and tokenizer mapping used for this run.
4. Add a verified resume workflow that checks model class, vocabulary, context length, and state-dictionary compatibility before loading weights.
5. Save optimizer state, global step, configuration, dataset/version identifiers, and evaluation history in future checkpoints.
6. Test generation and evaluate on held-out prompts before describing the model as conversational or production-ready.

## Repository inclusion

The inspected `.pt` file was supplied separately and is **not committed to this repository**. This report documents the inspection without publishing the binary checkpoint. Add it to a public release only after confirming that the dataset and model artifact are intended for public redistribution.
