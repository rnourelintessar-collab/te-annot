#!/usr/bin/env python
"""Sample genome windows with per-base TE labels; optionally add ONT-like errors (labels follow the edits).
Window positions depend only on SEED (errors use a separate RNG), so the same SEED with different
ERROR_RATE gives the same windows -> paired clean vs noisy comparison.
usage: make_windows.py hg38.fa te_labels.bed out.npz CHROMS N_WINDOWS ERROR_RATE SEED"""
import sys
import numpy as np
from pyfaidx import Fasta
from tqdm import tqdm

fa, bed, out, chroms, n_win, err, seed = sys.argv[1:8]
chroms, n_win, err, seed = chroms.split(","), int(n_win), float(err), int(seed)
L, MAX_N = 2000, 0.05
CLASSES = ["nonTE", "Alu", "L1", "SVA", "LTR", "DNA", "Satellite"]
CID = {c: i for i, c in enumerate(CLASSES)}
RARE = {"SVA", "Satellite", "DNA"}
ENC = np.full(256, 4, dtype=np.uint8)
for i, b in enumerate("ACGT"):
    ENC[ord(b)] = ENC[ord(b.lower())] = i
COMP = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
rng = np.random.default_rng(seed)            # window sampling
erng = np.random.default_rng(seed + 10_000)  # sequencing errors

genome = Fasta(fa, sequence_always_upper=True)
ints = {c: [] for c in chroms}
for line in open(bed):
    c, s, e, cls = line.split("\t")[:4]
    if c in ints:
        ints[c].append((int(s), int(e), CID[cls]))

sizes = np.array([len(genome[c]) for c in chroms], dtype=float)
per_chrom = rng.multinomial(n_win, sizes / sizes.sum())


def ont_errors(seq, lab):
    """Indel-dominant ONT-like noise (~40% sub, 30% del, 30% ins), homopolymer-biased."""
    if err <= 0:
        return seq, lab
    n = len(seq)
    homo = np.r_[False, seq[1:] == seq[:-1]]
    hit = erng.random(n) < err * np.where(homo, 1.8, 1.0)
    kind = erng.random(n)
    sub = hit & (kind < 0.4) & (seq < 4)
    dele = hit & (kind >= 0.4) & (kind < 0.7)
    ins = hit & (kind >= 0.7)
    s = seq.copy()
    s[sub] = (s[sub] + erng.integers(1, 4, sub.sum())) % 4
    counts = np.ones(n, dtype=np.int64)
    counts[dele] = 0
    counts[ins] += erng.geometric(0.6, ins.sum())
    out_s, out_l = np.repeat(s, counts), np.repeat(lab, counts)
    first = np.zeros(len(out_s), dtype=bool)
    first[np.cumsum(counts)[counts > 0] - counts[counts > 0]] = True
    out_s[~first] = erng.integers(0, 4, (~first).sum())
    return out_s.astype(np.uint8), out_l.astype(np.int8)


X = np.full((n_win, L), 4, dtype=np.uint8)
Y = np.full((n_win, L), -1, dtype=np.int8)
W_chrom, W_start, W_strand = [], [], []
k = 0
for c, n in zip(chroms, per_chrom):
    if n == 0:
        continue
    clen = len(genome[c])
    lab = np.zeros(clen, dtype=np.int8)
    for s, e, ci in sorted(ints[c], key=lambda t: -(t[1] - t[0])):  # small elements win on overlap
        lab[s:e] = ci
    seqc = ENC[np.frombuffer(str(genome[c][:]).encode(), dtype=np.uint8)]
    rare = [(s, e) for s, e, ci in ints[c] if CLASSES[ci] in RARE]
    got, tries = 0, 0
    pbar = tqdm(total=n, desc=c)
    while got < n and tries < n * 50:
        tries += 1
        span = L + 200
        if rare and rng.random() < 0.15:
            s, e = rare[rng.integers(len(rare))]
            start = int(np.clip((s + e) // 2 - span // 2 + rng.integers(-300, 300), 0, clen - span))
        else:
            start = int(rng.integers(0, clen - span))
        sq, lb = seqc[start:start + span], lab[start:start + span]
        if (sq == 4).mean() > MAX_N:
            continue
        minus = rng.random() < 0.5
        if minus:
            sq, lb = COMP[sq[::-1]], lb[::-1]
        sq, lb = ont_errors(sq, lb)
        m = min(L, len(sq))
        X[k, :m], Y[k, :m] = sq[:m], lb[:m]
        W_chrom.append(c); W_start.append(start); W_strand.append(-1 if minus else 1)
        k += 1; got += 1; pbar.update(1)
    pbar.close()

X, Y = X[:k], Y[:k]
np.savez_compressed(out, X=X, Y=Y, classes=np.array(CLASSES), chrom=np.array(W_chrom),
                    start=np.array(W_start, dtype=np.int64), strand=np.array(W_strand, dtype=np.int8))
frac = np.bincount(Y[Y >= 0].astype(int), minlength=len(CLASSES)) / (Y >= 0).sum()
print(f"{out}: {k} windows, err={err}")
print("  " + "  ".join(f"{c}:{f:.3f}" for c, f in zip(CLASSES, frac)))
