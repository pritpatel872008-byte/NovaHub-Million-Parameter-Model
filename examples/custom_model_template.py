import torch
from torch import nn

class CustomModel(nn.Module):
    """Starter GPT-style architecture for the Nova Hub upload-and-train notebook."""
    def __init__(self, vocab_size: int, block_size: int, n_embd: int = 128,
                 n_heads: int = 4, n_layers: int = 5, dropout: float = 0.1):
        super().__init__()
        if n_embd % n_heads != 0:
            raise ValueError("n_embd must be divisible by n_heads")
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        layer = nn.TransformerEncoderLayer(
            d_model=n_embd, nhead=n_heads, dim_feedforward=4*n_embd,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, input_ids):
        _, seq_len = input_ids.shape
        if seq_len > self.block_size:
            raise ValueError("Sequence length exceeds block_size")
        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.token_emb(input_ids) + self.pos_emb(positions)[None, :, :]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=input_ids.device, dtype=torch.bool),
            diagonal=1
        )
        x = self.blocks(x, mask=causal_mask)
        return self.head(self.norm(x))
