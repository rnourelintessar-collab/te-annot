#!/usr/bin/env python
"""README figures: training curve (from results/train.log) + per-class F1 clean vs 7% errors (results/metrics.json)."""
import json, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
m = json.load(open(res / "metrics.json"))

ep, loss, vf1 = [], [], []
for line in open(res / "train.log"):
    g = re.match(r"epoch (\d+): loss ([\d.]+) \| val macroF1 ([\d.]+)", line)
    if g:
        ep.append(int(g[1]) + 1); loss.append(float(g[2])); vf1.append(float(g[3]))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
a = ax[0]; a.plot(ep, loss, "o-", color="#1f3a52", label="training loss")
a.set_xlabel("epoch"); a.set_ylabel("training loss"); a.set_xticks(ep)
b = a.twinx(); b.plot(ep, vf1, "s-", color="#d08a2e", label="validation macro-F1 (chr21)")
b.set_ylabel("validation macro-F1"); b.set_ylim(0, 1)
a.set_title("Training")
h1, l1 = a.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8, frameon=False)

classes = list(m["test_clean"]["f1"].keys())
x = np.arange(len(classes)); w = 0.38
c = [m["test_clean"]["f1"][k] for k in classes]; o = [m["test_ont"]["f1"][k] for k in classes]
ax[1].bar(x - w / 2, c, w, label=f"no errors (macro-F1 {m['test_clean']['macro_f1']:.2f})", color="#1f3a52")
ax[1].bar(x + w / 2, o, w, label=f"7% Nanopore-like errors (macro-F1 {m['test_ont']['macro_f1']:.2f})", color="#d08a2e")
ax[1].set_xticks(x, classes); ax[1].set_ylim(0, 1.32); ax[1].set_yticks(np.arange(0, 1.01, 0.2)); ax[1].set_ylabel("F1 (per base)")
ax[1].set_title("Held-out chromosomes (chr22 + chrX)")
ax[1].legend(fontsize=8, frameon=False, loc="upper center", ncol=1)
ax[1].spines["top"].set_visible(False)
fig.tight_layout(); fig.savefig(res / "results.png", dpi=160)
print("wrote", res / "results.png")
