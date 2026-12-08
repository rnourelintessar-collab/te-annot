# te-annot: base-level transposable element annotation of Nanopore reads

A deep-learning model that reads a DNA sequence (e.g. an Oxford Nanopore read) and labels **every base** as
non-TE, **Alu, L1, SVA, LTR, DNA transposon or satellite**. Runs of identical labels give TE segments with
their boundaries, like a RepeatMasker annotation, but computed directly on raw, error-prone reads.

*Personal project, built on public data only.*

![results](results/results.png)

## Why
RepeatMasker compares sequences against a curated library of TE consensus sequences. It is the reference tool,
but it is slow on millions of reads and was designed for assemblies. A model that annotates reads directly and
fast could screen whole sequencing runs, for example to find reads carrying TE insertions that are absent from
the reference genome (polymorphic or somatic insertions).

## Data
| | |
|---|---|
| Genome | hg38 (UCSC) |
| Labels | UCSC RepeatMasker track: `Alu` (SINE/Alu), `L1` (LINE/L1), `SVA` (Retroposon/SVA), `LTR` (all LTR), `DNA` (all DNA transposons), `Satellite`; everything else = `nonTE` |
| Windows | 2 kb, random strand; 15% centred on rare classes (SVA, Satellite, DNA) |
| Train | chr1–chr20, 60,000 windows |
| Validation | chr21, 5,000 windows (model selection) |
| Test | chr22 + chrX, 10,000 windows, never seen during training |

**Nanopore-like errors** (training and noisy test): 7% error rate (40% substitutions, 30% deletions,
30% insertions, 1.8× more frequent in homopolymers). Labels follow the edits, so they stay exact after indels.
The clean and noisy test sets contain **the same windows**; only the errors differ.

## Model
Dilated residual 1D CNN → 4× downsampling → bidirectional LSTM → U-Net decoder with skip connections →
7-class output per base. 1.96 M parameters. Weighted cross-entropy (inverse square-root class frequency),
AdamW, one-cycle learning rate, 8 epochs, batch 64. Best epoch chosen on chr21.
Trained on a MacBook GPU (Apple silicon, PyTorch MPS) in about 75 minutes.

## Results (held-out chr22 + chrX)
| Test set | macro-F1 | TE vs non-TE F1 |
|---|---|---|
| no errors | 0.84 | 0.87 |
| 7% Nanopore-like errors | 0.82 | 0.85 |

| Per-base F1 | nonTE | Alu | L1 | SVA | LTR | DNA | Satellite |
|---|---|---|---|---|---|---|---|
| no errors | 0.86 | 0.98 | 0.90 | 0.91 | 0.71 | 0.57 | 0.95 |
| 7% errors | 0.84 | 0.98 | 0.88 | 0.92 | 0.65 | 0.50 | 0.95 |

Inference speed: about 0.37 Mb/s on an Apple-silicon GPU.

- Young, high-copy families (Alu, SVA, satellites) are recognised almost perfectly and are robust to errors.
- L1 is close behind (0.88).
- Old, decayed LTR and DNA transposons are the hardest classes and lose the most to sequencing errors.

## Limitations
- Labels come from RepeatMasker, so the model learns to reproduce RepeatMasker; its value is speed and
  robustness on raw reads, not beating RepeatMasker on the reference.
- Errors are simulated. Real R10.4.1 reads have a lower, more systematic error profile.
- Other TE families (MIR, L2, CR1, ...) and simple repeats are currently part of the `nonTE` class.
- 2 kb windows: a full-length L1 (~6 kb) is only seen in pieces.

## Roadmap
- [ ] Benchmark against RepeatMasker on the same noisy windows (accuracy and speed)
- [ ] Test on real HG002 R10.4.1 Nanopore reads (labels projected through minimap2 alignments)
- [ ] F1 by element age (RepeatMasker divergence)
- [ ] `predict.py`: FASTQ → BED of TE segments
- [ ] Add an "other TE" class

## Reproduce
```bash
conda env create -f environment.yml && conda activate te_annot
mkdir -p data results && cd data
curl -LO https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz
curl -LO https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/rmsk.txt.gz
gunzip hg38.fa.gz && samtools faidx hg38.fa
gzip -dc rmsk.txt.gz | awk 'BEGIN{OFS="\t"} $6 ~ /^chr([0-9]+|X)$/ {c="";
  if ($13=="Alu") c="Alu"; else if ($13=="L1") c="L1";
  else if ($12=="Retroposon" && $11 ~ /^SVA/) c="SVA"; else if ($12=="LTR") c="LTR";
  else if ($12=="DNA") c="DNA"; else if ($12=="Satellite") c="Satellite";
  if (c!="") print $6,$7,$8,c,$3,$10}' | sort -k1,1 -k2,2n > te_labels.bed
cd ..
TR=$(echo chr{1..20} | tr ' ' ',')
python src/make_windows.py data/hg38.fa data/te_labels.bed data/train.npz $TR 60000 0.07 1
python src/make_windows.py data/hg38.fa data/te_labels.bed data/val.npz chr21 5000 0.07 2
python src/make_windows.py data/hg38.fa data/te_labels.bed data/test_ont.npz chr22,chrX 10000 0.07 3
python src/make_windows.py data/hg38.fa data/te_labels.bed data/test_clean.npz chr22,chrX 10000 0 3
python src/train.py data results 8 | tee results/train.log
python src/evaluate.py data results
python src/figures.py results
```

## Author
Nour Rebahi, bioinformatics engineer · [LinkedIn](https://www.linkedin.com/in/nour-rebahi-6a886219a/)

## Run with Nextflow

The full workflow (windows, training, evaluation, figure) is also a Nextflow pipeline.

Quick test on a tiny synthetic genome (about a minute on a laptop CPU):

    nextflow run main.nf -profile test

Full run on hg38 (needs `data/hg38.fa`, `data/hg38.fa.fai` and `data/te_labels.bed`):

    nextflow run main.nf                 # inside the te_annot conda env
    nextflow run main.nf -profile conda  # or let Nextflow build the env from environment.yml

Options: `--epochs`, `--error_rate`, `--n_train`, `--outdir`. Outputs: `model.pt`, `metrics.json`, `train.log`, `results.png`.
A `docker` profile is also available (`docker build -t te-annot .` first).
