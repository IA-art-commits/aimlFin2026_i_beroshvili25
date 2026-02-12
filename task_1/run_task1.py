#!/usr/bin/env python3
"""
Task 1: CNN + synthetic cybersecurity dataset (DDoS-like burst windows)

Outputs (saved into task_1/):
- cnn_training_loss.png
- cnn_training_accuracy.png
- cnn_confusion_matrix.png
- (optional) toy_traffic_sequences.png
"""

import os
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


def make_ddos_windows(n_samples: int = 800, seq_len: int = 100, seed: int = 42):
    """
    Synthetic dataset:
    - benign: N(0,1)
    - attack-like: N(0,1) + multiple short bursts (spikes)
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, seq_len)).astype(np.float32)
    y = np.zeros((n_samples,), dtype=np.int64)

    idx_attack = rng.choice(n_samples, size=n_samples // 2, replace=False)
    y[idx_attack] = 1

    for i in idx_attack:
        centers = rng.choice(np.arange(10, seq_len - 10), size=6, replace=False)
        for c in centers:
            X[i, c:c+3] += rng.uniform(3.0, 6.0)

    # standardize for stable training
    X = (X - X.mean()) / (X.std() + 1e-8)
    return X, y


class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(32, 2)

    def forward(self, x):
        z = self.features(x).squeeze(-1)
        return self.head(z)


def confusion_matrix_2x2(y_true, y_pred):
    cm = np.zeros((2, 2), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1
    return cm


def main():
    ensure_dir(OUTDIR)

    # --- data
    X, y = make_ddos_windows(n_samples=800, seq_len=100, seed=42)
    idx = np.arange(len(X))
    np.random.default_rng(0).shuffle(idx)
    split = int(0.8 * len(X))
    tr, te = idx[:split], idx[split:]

    Xtr = torch.tensor(X[tr]).unsqueeze(1)
    ytr = torch.tensor(y[tr])
    Xte = torch.tensor(X[te]).unsqueeze(1)
    yte = torch.tensor(y[te])

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)

    # --- model + train
    model = CNN1D()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    losses, acc = [], []
    for epoch in range(6):
        model.train()
        tot, cor, tl = 0, 0, 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

            tl += loss.item() * len(xb)
            cor += (logits.argmax(1) == yb).sum().item()
            tot += len(xb)

        losses.append(tl / tot)
        acc.append(cor / tot)

    # --- evaluate
    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(1).cpu().numpy()
    cm = confusion_matrix_2x2(y[te], pred)

    # --- plots
    plt.figure(figsize=(6.5, 3.6))
    plt.plot(losses, marker="o")
    plt.title("CNN training loss (synthetic DDoS windows)")
    plt.xlabel("epoch")
    plt.ylabel("cross-entropy loss")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "cnn_training_loss.png"), dpi=180)
    plt.close()

    plt.figure(figsize=(6.5, 3.6))
    plt.plot(acc, marker="o")
    plt.title("CNN training accuracy (synthetic DDoS windows)")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "cnn_training_accuracy.png"), dpi=180)
    plt.close()

    plt.figure(figsize=(4.6, 3.8))
    plt.imshow(cm, aspect="auto")
    plt.title("CNN confusion matrix (test)")
    plt.xlabel("predicted")
    plt.ylabel("true")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.xticks([0, 1], ["benign", "attack"])
    plt.yticks([0, 1], ["benign", "attack"])
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "cnn_confusion_matrix.png"), dpi=180)
    plt.close()

    print("[Task 1] Done. Images saved in:", OUTDIR)


if __name__ == "__main__":
    main()
