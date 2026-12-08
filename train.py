import urllib.request
import torch
from src.nova_gpt import *

url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
try:
    text = urllib.request.urlopen(url, timeout=20).read().decode("utf-8")
except Exception as exc:
    print("Dataset download failed; using fallback corpus:", exc)
    text = ("Nova Hub teaches machine learning. Models learn patterns from examples. " * 3000)

chars = sorted(set(text))
stoi = {c:i for i,c in enumerate(chars)}
itos = {i:c for c,i in stoi.items()}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
cut = int(0.9 * len(data))
train_data, val_data = data[:cut], data[cut:]
device = "cuda" if torch.cuda.is_available() else "cpu"
model = NovaGPT(len(chars)).to(device)
count = parameter_count(model)
print("Device:", device, "| Vocabulary:", len(chars), "| Trainable parameters:", f"{count:,}")
assert count >= 1_000_000, "Model is below one million parameters. Check the configuration."

def get_batch():
    ix = torch.randint(len(train_data)-BLOCK_SIZE-1, (BATCH_SIZE,))
    x = torch.stack([train_data[i:i+BLOCK_SIZE] for i in ix]).to(device)
    y = torch.stack([train_data[i+1:i+BLOCK_SIZE+1] for i in ix]).to(device)
    return x, y

@torch.no_grad()
def evaluate(source, batches=20):
    model.eval()
    losses = []
    for _ in range(batches):
        ix = torch.randint(len(source)-BLOCK_SIZE-1, (BATCH_SIZE,))
        x = torch.stack([source[i:i+BLOCK_SIZE] for i in ix]).to(device)
        y = torch.stack([source[i+1:i+BLOCK_SIZE+1] for i in ix]).to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses)/len(losses)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
model.train()
for step in range(MAX_ITERS):
    if step % EVAL_INTERVAL == 0 or step == MAX_ITERS-1:
        print(f"step {step}: train loss={evaluate(train_data):.4f}, val loss={evaluate(val_data):.4f}")
    xb, yb = get_batch()
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

model.eval()
seed = torch.zeros((1,1), dtype=torch.long, device=device)
sample = model.generate(seed, 400)[0].tolist()
print("\n--- Generated sample ---\n", "".join(itos[int(i)] for i in sample))
torch.save({"model_state_dict":model.state_dict(), "stoi":stoi, "itos":itos}, "nova_million_model.pt")
print("Saved nova_million_model.pt")
