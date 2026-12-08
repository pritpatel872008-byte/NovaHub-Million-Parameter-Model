You are extending Nova Hub's educational PyTorch decoder-only Transformer repository.

Requirements:
1. Preserve a beginner-friendly, runnable Google Colab workflow.
2. Keep at least 1,000,000 trainable parameters and calculate the exact count from the instantiated model.
3. Explain character tokenization, embeddings, causal self-attention, residual connections, layer normalization, next-token prediction, cross-entropy loss, backpropagation, and AdamW.
4. Add tests for parameter count, forward-pass dimensions, generation, and checkpoint save/load.
5. Keep a CPU fallback and make batch size and training iterations configurable.
6. Never fabricate training metrics or claim a run succeeded unless it was executed.
7. Do not claim this educational model is equivalent to ChatGPT or a production LLM.
8. Document dataset source and any redistribution considerations.
Return complete changed files and exact run instructions.
