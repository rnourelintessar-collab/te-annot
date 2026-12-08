#!/usr/bin/env python
"""Per-base TE segmentation: CNN encoder -> BiLSTM -> U-Net decoder.
usage: train.py data/ results/ EPOCHS"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

dd, outd = Path(sys.argv[1]), Path(sys.argv[2]); outd.mkdir(exist_ok=True)
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
BS = 64
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)
print("device:", dev)


def load(name):
    z = np.load(dd / f"{name}.npz")
    return torch.from_numpy(z["X"]), torch.from_numpy(z["Y"]), [str(c) for c in z["classes"]]


Xtr, Ytr, CLASSES = load("train")
Xva, Yva, _ = load("val")
K = len(CLASSES)


class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 9, padding=4 * d, dilation=d); self.b1 = nn.BatchNorm1d(c)
        self.c2 = nn.Conv1d(c, c, 9, padding=4 * d, dilation=d); self.b2 = nn.BatchNorm1d(c)

    def forward(self, x):
        return F.gelu(x + self.b2(self.c2(F.gelu(self.b1(self.c1(x))))))


class TESeg(nn.Module):
    def __init__(self, k, w=64):
        super().__init__()
        self.emb = nn.Embedding(5, 16)
        self.inp = nn.Conv1d(16, w, 9, padding=4)
        self.enc1 = nn.Sequential(Block(w, 1), Block(w, 2))
        self.down1 = nn.Conv1d(w, 2 * w, 4, stride=2, padding=1)
        self.enc2 = nn.Sequential(Block(2 * w, 1), Block(2 * w, 4))
        self.down2 = nn.Conv1d(2 * w, 2 * w, 4, stride=2, padding=1)
        self.mid = nn.Sequential(Block(2 * w, 2), Block(2 * w, 8))
        self.lstm = nn.LSTM(2 * w, w, batch_first=True, bidirectional=True)
        self.up2 = nn.ConvTranspose1d(2 * w, 2 * w, 2, stride=2)
        self.dec2 = Block(2 * w, 1)
        self.up1 = nn.ConvTranspose1d(2 * w, w, 2, stride=2)
        self.dec1 = Block(w, 1)
        self.head = nn.Conv1d(w, k, 1)

    def forward(self, x):
        h1 = self.enc1(self.inp(self.emb(x).transpose(1, 2)))
        h2 = self.enc2(self.down1(h1))
        m = self.mid(self.down2(h2))
        m = self.lstm(m.transpose(1, 2))[0].transpose(1, 2)
        d2 = self.dec2(self.up2(m) + h2)
        d1 = self.dec1(self.up1(d2) + h1)
        return self.head(d1)


def run(model, X, bs=256):
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            preds.append(model(X[i:i + bs].to(dev).long()).argmax(1).cpu())
    return torch.cat(preds)


def scores(pred, Y):
    m = Y >= 0
    p, y = pred[m].numpy().astype(np.int64), Y[m].numpy().astype(np.int64)
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    te_y, te_p = y > 0, p > 0
    f1_bin = 2 * (te_y & te_p).sum() / max(te_y.sum() + te_p.sum(), 1)
    return dict(acc=float(tp.sum() / cm.sum()), macro_f1=float(f1.mean()), te_mask_f1=float(f1_bin),
                f1={c: round(float(v), 4) for c, v in zip(CLASSES, f1)}, confusion=cm.tolist())


freq = np.bincount(Ytr[Ytr >= 0].numpy().astype(np.int64), minlength=K) / (Ytr >= 0).sum().item()
wts = torch.tensor((1 / np.sqrt(np.maximum(freq, 1e-6))), dtype=torch.float32)
wts = (wts / wts.mean()).to(dev)
print("class freq:", {c: round(float(f), 4) for c, f in zip(CLASSES, freq)})

model = TESeg(K).to(dev)
print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
dl = DataLoader(TensorDataset(Xtr, Ytr), batch_size=BS, shuffle=True, drop_last=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * len(dl))
best, hist = -1, []
for ep in range(EPOCHS):
    model.train(); t0, tot = time.time(), 0.0
    for i, (x, y) in enumerate(dl):
        x, y = x.to(dev).long(), y.to(dev).long()
        loss = F.cross_entropy(model(x), y, weight=wts, ignore_index=-1)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); tot += loss.item()
        if i % 200 == 0:
            print(f"  ep{ep} step {i}/{len(dl)} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    va = scores(run(model, Xva), Yva)
    hist.append(dict(epoch=ep, loss=tot / len(dl), val_macro_f1=va["macro_f1"], val_f1=va["f1"]))
    print(f"epoch {ep}: loss {tot / len(dl):.4f} | val macroF1 {va['macro_f1']:.3f} | TE-mask F1 "
          f"{va['te_mask_f1']:.3f} | {va['f1']} | {time.time() - t0:.0f}s", flush=True)
    if va["macro_f1"] > best:
        best = va["macro_f1"]; torch.save(model.state_dict(), outd / "model.pt")

model.load_state_dict(torch.load(outd / "model.pt", map_location=dev))
res = dict(history=hist, val=scores(run(model, Xva), Yva))
for f in sorted(dd.glob("test_*.npz")):
    Xte, Yte, _ = load(f.stem)
    t0 = time.time(); pred = run(model, Xte); dt = time.time() - t0
    res[f.stem] = scores(pred, Yte) | dict(bases_per_sec=float((Yte >= 0).sum() / dt))
    r = res[f.stem]
    print(f"{f.stem}: macroF1 {r['macro_f1']:.3f} | TE-mask F1 {r['te_mask_f1']:.3f} | "
          f"{r['bases_per_sec'] / 1e6:.2f} Mb/s | {r['f1']}")
json.dump(res, open(outd / "metrics.json", "w"), indent=2)
