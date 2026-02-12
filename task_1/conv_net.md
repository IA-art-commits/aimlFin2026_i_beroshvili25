# Convolutional Neural Networks (CNNs)

## Comprehensive description
A **convolutional neural network (CNN)** is a neural network architecture designed for data where **nearby values are related**—for example pixels in an image, samples in audio, or measurements in a time window of network traffic. The key operation is the **convolution**: a small trainable filter (kernel) slides over the input and produces an output called a **feature map**. Each output value is a weighted sum of a local neighborhood, so a convolution layer naturally detects **local motifs** such as edges, repeated byte patterns, or short bursts in traffic.

CNNs differ from fully-connected networks in two important ways. First, they use **local receptive fields**: a neuron “sees” only a small portion of the input at a time, which matches how real-world patterns usually appear. Second, they use **weight sharing**: the same kernel is reused at every position. This drastically reduces the number of parameters and makes the detector robust—if a burst occurs a little earlier or later, the same kernel can still detect it.

A typical CNN stacks several layers:
- **Convolution** layers to learn motif detectors,
- **Activation** functions (commonly ReLU) to add nonlinearity,
- **Pooling/striding** to downsample and keep strong evidence,
- **(Optional) normalization** such as BatchNorm,
- A **classification head** (often a linear layer) to produce final predictions.

As depth increases, the network learns a **hierarchy**: early layers detect simple features; deeper layers combine them into more complex indicators.

---

## Visualizations

### 1) Convolution sliding window (1D)
![1D convolution illustration](./cnn_1d_convolution.png)

### 2) Toy time-series traffic windows (benign vs bursty)
![Toy traffic sequences](./toy_traffic_sequences.png)

### 3) Example CNN pipeline
![CNN architecture](./cnn_architecture.png)

---

## Practical cybersecurity example: bursty DDoS-like window detection

### Problem statement
Given a short time window (100 time steps) of traffic statistics, classify it as:
- `0` = benign
- `1` = attack-like (contains bursty spikes)

This resembles a real detection problem where you compute features such as **bytes-per-second**, **requests-per-second**, or **packets-per-second** and then detect sustained anomalous bursts.

### Included data (CSV sample)
```csv
id,y,x0,x1,x2,x3,x4,x5,x6,x7,x8,x9,...,x99
0,0,0.12,-0.31,0.44,-0.05,0.30,-0.60,0.11,0.08,-0.22,0.33,...,-0.19
1,0,-0.40,0.09,0.18,0.02,-0.12,0.25,-0.30,0.08,0.14,-0.15,...,0.05
2,1,0.02,0.21,0.05,3.88,4.12,0.10,-0.08,0.02,0.15,-0.04,...,0.12
3,1,-0.11,0.05,0.03,0.08,4.55,4.01,0.09,-0.02,0.05,0.06,...,-0.08
```

> The full dataset is generated **deterministically** in the code below, so no extra files are needed.

---

## Python source code (data generation + CNN training in PyTorch)
```python
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix

def make_toy_ddos_dataset(n_samples=2000, seq_len=100, seed=42):
    '''Benign ~ Gaussian noise; attack adds short high bursts.'''
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, seq_len)).astype(np.float32)
    y = np.zeros((n_samples,), dtype=np.int64)

    # Half attack
    idx_attack = rng.choice(n_samples, size=n_samples // 2, replace=False)
    y[idx_attack] = 1

    # Inject bursts (spikes) into attack sequences
    for i in idx_attack:
        centers = rng.choice(np.arange(10, seq_len - 10), size=6, replace=False)
        for c in centers:
            X[i, c:c+3] += rng.uniform(3.0, 6.0)

    # Standardize (global)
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

# Data
X, y = make_toy_ddos_dataset()
idx = np.arange(len(X))
np.random.default_rng(0).shuffle(idx)
split = int(0.8 * len(X))
tr, te = idx[:split], idx[split:]

Xtr = torch.tensor(X[tr]).unsqueeze(1)
ytr = torch.tensor(y[tr])
Xte = torch.tensor(X[te]).unsqueeze(1)
yte = torch.tensor(y[te])

train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)

# Train
model = CNN1D()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

model.train()
for epoch in range(8):
    for xb, yb in train_loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()

# Evaluate
model.eval()
with torch.no_grad():
    pred = model(Xte).argmax(dim=1).numpy()
print(confusion_matrix(y[te], pred))
print(classification_report(y[te], pred, digits=4))
```

### Why CNNs are a good fit
A 1D CNN learns **local temporal motifs** (short bursts, sharp changes, repeated micro-patterns) and combines them into a robust decision rule. That’s exactly the kind of structure common in traffic anomalies and many other cybersecurity signals.

### ## Python source code 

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
