# Transformer Networks and cybersecurity applications

## Comprehensive description
A **Transformer** is a neural network architecture for sequences that replaces recurrence with **self-attention**. Instead of reading tokens one-by-one like an RNN, a Transformer processes tokens in parallel and learns how every token relates to every other token. This is especially useful when important evidence is spread out across a long sequence (for example, a login event followed much later by suspicious file access).

A standard Transformer layer contains:
1. **Multi-Head Self-Attention (MHSA)**: multiple attention “heads” compute different relationship patterns in the same sequence.
2. **Feed-Forward Network (FFN)**: a small MLP applied to each position to increase expressiveness.
3. **Residual connections + LayerNorm**: improve gradient flow and stability.

Self-attention uses **Queries (Q)**, **Keys (K)**, and **Values (V)**. For each token, attention scores compare its query with every key, then a softmax turns scores into weights. The output is a weighted sum of values:
\[
\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]
Because the model can attend globally, it can learn “attack-chain” dependencies that span many steps.

Transformers also need **positional information**. A common approach is **sinusoidal positional encoding**, which adds sine/cosine signals of different frequencies to token embeddings. This allows the model to infer relative distance and order.

---

## Visualizations required by the task

### 1) Attention layer mechanism (heatmap)
![Attention heatmap](./attention_heatmap.png)

### 2) Positional encoding
![Positional encoding curves](./positional_encoding_curves.png)

![Positional encoding matrix](./positional_encoding_matrix.png)

---

## Applications in cybersecurity
- **Log anomaly detection / SOC analytics**: model sequences of events from SIEM/EDR. Attention can connect distant but related actions (failed logins → new process → network beaconing).
- **Phishing and malicious text detection**: Transformers are strong at email/URL/HTML classification because context matters (e.g., “verify your account” near a domain mismatch).
- **Network behavior modeling**: tokenize flow features or request sequences; attention captures multi-stage behaviors like scanning → brute force → exploitation.
- **Malware analysis**: byte- or opcode-level Transformers can learn long-range dependencies in binaries and highlight suspicious regions via attention patterns.
- **Alert/IOC correlation**: join indicators across sources; attention learns which fields matter for linking related alerts.

---

## Minimal code to reproduce the required visuals
(These plots were generated using NumPy + Matplotlib; see the code snippets inside this file if you want to regenerate them.)
---

## Python source code (synthetic data + Transformer + training + attention/positional encoding)

```python
# Run this file: task_2/run_task2.py
# It generates synthetic sequences, trains a Transformer, and saves:
# positional_encoding_curves.png, positional_encoding_matrix.png,
# transformer_training_loss.png, transformer_training_accuracy.png,
# attention_heatmap_trained.png

# (Paste the full contents of task_2/run_task2.py here)
#!/usr/bin/env python3
"""
Task 2: Transformer + synthetic log-token dataset

Outputs (saved into task_2/):
- positional_encoding_curves.png
- positional_encoding_matrix.png
- transformer_training_loss.png
- transformer_training_accuracy.png
- attention_heatmap_trained.png
"""

import os
from typing import List, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
torch.set_num_threads(1)
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


OUTDIR = os.path.dirname(__file__)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


VOCAB = [
    "[PAD]", "[CLS]",
    "LOGIN_OK", "LOGIN_FAIL",
    "GET_/", "POST_/login",
    "ADMIN", "SUDO",
    "PROC_START", "FILE_READ",
    "DNS", "C2_BEACON",
    "OK_200", "ERR_403",
    "UA_NORMAL"
]
stoi = {t: i for i, t in enumerate(VOCAB)}
PAD = stoi["[PAD]"]


def positional_encoding(max_len: int = 128, d_model: int = 32) -> np.ndarray:
    pe = np.zeros((max_len, d_model), dtype=np.float32)
    pos = np.arange(max_len)[:, None]
    i = np.arange(d_model)[None, :]
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / d_model)
    angles = pos * angle_rates
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe


def gen_sequence(is_attack: bool, rng: np.random.Generator, max_len: int = 24) -> List[int]:
    base = rng.choice(
        ["LOGIN_OK", "GET_/", "OK_200", "UA_NORMAL", "DNS", "FILE_READ", "PROC_START"],
        size=rng.integers(8, max_len - 3),
        replace=True
    ).tolist()

    if is_attack:
        chain = ["LOGIN_FAIL", "LOGIN_FAIL", "POST_/login", "ERR_403", "SUDO", "ADMIN", "C2_BEACON"]
        pos = int(rng.integers(1, len(base)))
        for tok in chain:
            base.insert(min(pos, len(base)), tok)
            pos += int(rng.integers(1, 3))
    else:
        if rng.random() < 0.25:
            base.insert(int(rng.integers(1, len(base))), "LOGIN_FAIL")

    seq = ["[CLS]"] + base
    seq = seq[:max_len]
    ids = [stoi.get(t, PAD) for t in seq]
    ids += [PAD] * (max_len - len(ids))
    return ids


def make_dataset(n: int = 1200, max_len: int = 24, seed: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.zeros((n, max_len), dtype=np.int64)
    y = np.zeros((n,), dtype=np.int64)
    for i in range(n):
        is_attack = (i < n // 2)
        y[i] = 1 if is_attack else 0
        X[i] = gen_sequence(is_attack, rng, max_len=max_len)
    idx = np.arange(n)
    rng.shuffle(idx)
    return X[idx], y[idx]


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size: int, max_len: int = 24, d_model: int = 32, n_heads: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)

        pe = positional_encoding(max_len=max_len, d_model=d_model)
        self.register_buffer("pos_enc", torch.tensor(pe)[None, :, :])  # (1,L,D)

        self.mha = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def forward(self, ids, need_attn: bool = False):
        mask = (ids == PAD)
        x = self.emb(ids) + self.pos_enc[:, :ids.size(1), :]
        attn_out, attn_w = self.mha(
            x, x, x,
            key_padding_mask=mask,
            need_weights=need_attn,
            average_attn_weights=False
        )
        x = self.ln1(x + attn_out)
        x = self.ln2(x + self.ff(x))
        cls = x[:, 0, :]
        return self.head(cls), attn_w


def main():
    ensure_dir(OUTDIR)

    # --- Positional encoding plots
    pe = positional_encoding(max_len=128, d_model=32)

    plt.figure(figsize=(9, 3.3))
    for k in range(6):
        plt.plot(pe[:80, k], label=f"dim {k}")
    plt.title("Sinusoidal positional encoding (first 6 dimensions)")
    plt.xlabel("position")
    plt.ylabel("value")
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "positional_encoding_curves.png"), dpi=180)
    plt.close()

    plt.figure(figsize=(8, 4.2))
    plt.imshow(pe[:80, :32], aspect="auto")
    plt.title("Positional encoding matrix (positions × dimensions)")
    plt.xlabel("model dimension")
    plt.ylabel("position")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "positional_encoding_matrix.png"), dpi=180)
    plt.close()

    # --- Dataset
    X, y = make_dataset(n=1200, max_len=24, seed=7)
    split = int(0.8 * len(X))
    Xtr, ytr = torch.tensor(X[:split]), torch.tensor(y[:split])
    Xte, yte = torch.tensor(X[split:]), torch.tensor(y[split:])

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)

    # --- Train transformer
    model = TransformerClassifier(vocab_size=len(VOCAB), max_len=X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()

    losses, acc = [], []
    for epoch in range(6):
        model.train()
        tot, cor, tl = 0, 0, 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            logits, _ = model(xb, need_attn=False)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

            tl += loss.item() * len(xb)
            cor += (logits.argmax(1) == yb).sum().item()
            tot += len(xb)
        losses.append(tl / tot)
        acc.append(cor / tot)

    plt.figure(figsize=(6.5, 3.6))
    plt.plot(losses, marker="o")
    plt.title("Transformer training loss (synthetic log sequences)")
    plt.xlabel("epoch")
    plt.ylabel("cross-entropy loss")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "transformer_training_loss.png"), dpi=180)
    plt.close()

    plt.figure(figsize=(6.5, 3.6))
    plt.plot(acc, marker="o")
    plt.title("Transformer training accuracy (synthetic log sequences)")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "transformer_training_accuracy.png"), dpi=180)
    plt.close()

    # --- Attention heatmap (head 0) for one sample
    model.eval()
    with torch.no_grad():
        _, attn = model(Xte[:1], need_attn=True)  # (1, heads, L, L)

    att = attn[0, 0].cpu().numpy()
    ids = Xte[0].cpu().numpy().tolist()
    tokens = [VOCAB[i] for i in ids]
    L = max(tokens.index("[PAD]"), 8) if "[PAD]" in tokens else len(tokens)

    plt.figure(figsize=(7.2, 6))
    plt.imshow(att[:L, :L], aspect="auto")
    plt.xticks(range(L), tokens[:L], rotation=45, ha="right", fontsize=8)
    plt.yticks(range(L), tokens[:L], fontsize=8)
    plt.title("Self-attention weights (trained Transformer, head 0)")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "attention_heatmap_trained.png"), dpi=180)
    plt.close()

    print("[Task 2] Done. Images saved in:", OUTDIR)


if __name__ == "__main__":
    main()

