import torch
import torch.nn as nn
from torch.nn import functional as F

# 7 blocks puts this configuration above 1M parameters for a 65-character vocabulary.
BATCH_SIZE, BLOCK_SIZE, MAX_ITERS = 32, 128, 1000
EVAL_INTERVAL, LEARNING_RATE = 200, 3e-4
N_EMBD, N_HEAD, N_LAYER, DROPOUT = 128, 4, 7, 0.1

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)
    def forward(self, x):
        B,T,C = x.shape
        k,q = self.key(x), self.query(x)
        w = q @ k.transpose(-2,-1) * (k.shape[-1] ** -0.5)
        w = w.masked_fill(self.tril[:T,:T] == 0, float("-inf"))
        w = self.dropout(F.softmax(w, dim=-1))
        return self.dropout(w @ self.value(x))

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        hs = N_EMBD // N_HEAD
        self.heads = nn.ModuleList([Head(hs) for _ in range(N_HEAD)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)
    def forward(self, x):
        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_EMBD, 4*N_EMBD), nn.ReLU(),
                                 nn.Linear(4*N_EMBD, N_EMBD), nn.Dropout(DROPOUT))
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa, self.ffwd = MultiHeadAttention(), FeedForward()
        self.ln1, self.ln2 = nn.LayerNorm(N_EMBD), nn.LayerNorm(N_EMBD)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        return x + self.ffwd(self.ln2(x))

class NovaGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)
    def forward(self, idx, targets=None):
        B,T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        logits = self.lm_head(self.ln_f(self.blocks(x)))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(B*T,-1), targets.reshape(B*T))
        return logits, loss
    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits,_ = self(idx[:,-BLOCK_SIZE:])
            probs = F.softmax(logits[:,-1,:] / 0.8, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        return idx

def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
