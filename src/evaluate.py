#!/usr/bin/env python
"""Evaluate a trained TESeg model (results/model.pt) on val + every data/test_*.npz without retraining.
usage: evaluate.py data/ results/"""
import json, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

dd, outd = Path(sys.argv[1]), Path(sys.argv[2])
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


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


def load(f):
    z = np.load(f)
    return torch.from_numpy(z["X"]), torch.from_numpy(z["Y"]), [str(c) for c in z["classes"]]


def run(model, X, bs=256):
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            preds.append(model(X[i:i + bs].to(dev).long()).argmax(1).cpu())
    return torch.cat(preds)


def scores(pred, Y, classes):
    K = len(classes)
    m = Y >= 0
    p, y = pred[m].numpy().astype(np.int64), Y[m].numpy().astype(np.int64)
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    te_y, te_p = y > 0, p > 0
    f1_bin = 2 * (te_y & te_p).sum() / max(te_y.sum() + te_p.sum(), 1)
    return dict(acc=float(tp.sum() / cm.sum()), macro_f1=float(f1.mean()), te_mask_f1=float(f1_bin),
                f1={c: round(float(v), 4) for c, v in zip(classes, f1)},
                precision={c: round(float(v), 4) for c, v in zip(classes, prec)},
                recall={c: round(float(v), 4) for c, v in zip(classes, rec)}, confusion=cm.tolist())


files = [dd / "val.npz"] + sorted(dd.glob("test_*.npz"))
_, _, CLASSES = load(files[0])
model = TESeg(len(CLASSES)).to(dev)
model.load_state_dict(torch.load(outd / "model.pt", map_location=dev))
print("device:", dev)
res = {}
for f in files:
    try:
        X, Y, _ = load(f)
    except (zipfile.BadZipFile, OSError, ValueError) as e:
        print(f"!! {f.name} is broken ({e.__class__.__name__}) -> delete it and rebuild with make_windows.py")
        continue
    t0 = time.time(); pred = run(model, X)
    if dev == "mps": torch.mps.synchronize()
    dt = time.time() - t0
    r = scores(pred, Y, CLASSES) | dict(n_windows=len(X), bases_per_sec=float((Y >= 0).sum() / dt))
    res[f.stem] = r
    print(f"{f.stem}: macroF1 {r['macro_f1']:.3f} | TE-mask F1 {r['te_mask_f1']:.3f} | "
          f"{r['bases_per_sec'] / 1e6:.2f} Mb/s | {r['f1']}")
json.dump(res, open(outd / "metrics.json", "w"), indent=2)
print("wrote", outd / "metrics.json")
