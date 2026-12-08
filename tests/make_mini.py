#!/usr/bin/env python
"""Tiny synthetic genome + TE labels for `nextflow run main.nf -profile test` (smoke test only, not real biology)."""
from pathlib import Path
import numpy as np
from pyfaidx import Faidx

rng = np.random.default_rng(0)
out = Path(__file__).resolve().parent / "data"
out.mkdir(exist_ok=True)
classes = ["Alu", "L1", "SVA", "LTR", "DNA", "Satellite"]
with open(out / "mini.fa", "w") as fa, open(out / "mini.bed", "w") as bed:
    for chrom in ["chr1", "chr2", "chr21", "chr22"]:
        n = 100_000
        seq = "".join(rng.choice(list("ACGT"), n))
        fa.write(f">{chrom}\n" + "\n".join(seq[i:i + 60] for i in range(0, n, 60)) + "\n")
        starts = sorted(rng.choice(np.arange(1_000, n - 7_000, 500), 36, replace=False))
        for i, s in enumerate(starts):
            ln = int(rng.integers(200, 6_000))
            bed.write(f"{chrom}\t{s}\t{s + ln}\t{classes[i % 6]}\t{int(rng.integers(0, 300))}\t+\n")
Faidx(str(out / "mini.fa"))
print("wrote", out)
