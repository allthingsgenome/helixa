<p align="center">
  <img src="assets/logo.png" alt="helixa" width="540" />
</p>

<p align="center">
  <strong>Lightweight, fragment-native deep learning for human promoter activity prediction, variant scoring, and regulatory grammar.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0D7377.svg" alt="License: MIT" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-11223A.svg" alt="Python 3.11 | 3.12" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.3%2B-E86A33.svg" alt="PyTorch 2.3+" /></a>
  <a href="https://huggingface.co/allthingsgenome/helixa-k562"><img src="https://img.shields.io/badge/Hugging%20Face-helixa--k562-14B8A6.svg" alt="Hugging Face Model" /></a>
</p>

Helixa is an open-source PyTorch package, CLI, and `safetensors` model family for quantitative human promoter activity prediction, variant effect scoring, and nucleotide-resolution regulatory grammar discovery. Powered by **`HelixaNet`** — a compact **517,143-parameter** fragment-native hybrid CNN–Transformer — Helixa scores variable-length promoter sequences without requiring TSS-centered alignment, maps activating and repressive transcription factor (TF) motifs via batched *in-silico* mutagenesis (ISM), and trains custom models across cell types and MPRA formats.

---

## Table of Contents

| Section | Contents |
| --- | --- |
| [**Overview**](#overview) | What Helixa does, core capabilities, and how the `HelixaNet` architecture works |
| [**Verified Benchmarks**](#verified-benchmarks) | Head-to-head K562 evaluation against PARM across 4 GSE301246 validation suites |
| [**Installation**](#installation) | Recommended `pixi` workflow and standard `pip` installation |
| [**Quick Start**](#quick-start) | Python API and CLI examples for `predict`, `score-variants`, `mutagenesis`, `plot`, and `train` |
| [**Documentation**](#documentation) | [CLI Reference](docs/cli.md) · [Python API](docs/python-api.md) · [Architecture](docs/architecture.md) · [Training](docs/training.md) · [Benchmarks](docs/benchmarks.md) · [Publishing](docs/publishing.md) |
| [**Citation & License**](#citation--license) | Citing Helixa and MIT License |

---

## Overview

Quantitative promoter assays (such as promoter MPRAs) measure unaligned DNA fragments spanning widely varying lengths, where transcriptional output depends on both individual transcription factor binding motifs and their strand orientation, spacing, and adjacent dinucleotide interactions. **Helixa** provides an end-to-end modeling and interpretation toolkit designed directly for this setting.

### What Helixa Can Do

- **Zero-shot promoter activity prediction (`helixa predict`):** Score arbitrary variable-length DNA strings or FASTA files in `Log2RPM` activity units with calibrated 5-fold ensemble predictions and cross-fold uncertainty (`--include-std`).
- **Zero-shot variant effect scoring (`helixa score-variants`):** Quantify predicted activity changes (`alt − ref` and `delta_std`) for SNVs and indels directly from TSV/CSV tables or VCF files paired with a reference FASTA.
- **In-silico mutagenesis & TF motif mapping (`helixa mutagenesis`, `helixa plot`):** Run exhaustive single-nucleotide mutagenesis (`3L + 1` perturbations in a single batched pass), detect activating and repressive TF binding sites on both strands with a built-in pure-NumPy PWM scanner (using the bundled core human promoter motif panel or any MEME/JASPAR file — zero external binaries required), and render 3-panel publication figures (PDF, PNG, or SVG).
- **Multi-format custom training (`helixa train`):** Train single-fold or feature-grouped K-fold ensembles on new cell types or stimulus conditions directly from **TSV/CSV**, **BED + reference FASTA**, **pre-encoded CSR `.npy`**, or **PARM `.hdf5`** inputs, with automatic GPU mixed precision (`bf16`, `fp16` + `GradScaler`, or CPU `fp32`), EMA + BatchNorm resync, post-training affine calibration, and epoch/scatter diagnostics.
- **Held-out evaluation & portable `safetensors` releases (`helixa evaluate`, `helixa export`):** Compute fragment-, feature-, and promoter-level test metrics with scatter plots, and load or distribute checksummed `safetensors` bundles from local paths or Hugging Face Hub via `HelixaEnsemble.from_pretrained("k562")`.

### Architecture (`HelixaNet`)

Each `HelixaNet` fold is a **517,143-parameter** fragment-native hybrid CNN–Transformer engineered for unaligned promoter fragments up to 600 bp (wrapped with 5′ `CAGTGAT` / 3′ `CACGACG` adaptors and centered zero-padding):

```text
DNA (4×600, masked) ─▶ Multi-Scale Hybrid Stem (k=7,11,15: RC + Dir + Dinuc Epistasis)
                    ─▶ 3-Stage Mask-Aware Dilated ResNeXt-SE Trunk (64 → 96 → 128, L: 300 → 150 → 75)
                    ─▶ Asymmetric Relative-Position Transformer + SwiGLU (75 tokens, 4 heads)
                    ─▶ Mask-Aware Multi-Query Cross-Attention Readout (8 queries + max/mean + log len)
                    ─▶ Per-Fold Affine Calibration & 5-Fold Ensemble Average
```

1. **Fragment-native masking:** A valid-base mask derived directly from the zero-padded one-hot input is propagated through every pooling, squeeze-and-excitation, and attention layer so short (70 bp) and long (600 bp) sequences are handled identically without TSS-alignment assumptions or padding leakage.
2. **Multi-scale hybrid stem with dinucleotide epistasis (`k = 7, 11, 15`):** Each kernel scale splits filters 50/50 between reverse-complement-shared (orientation-agnostic) and strand-directional motif detectors, augmented with triple-centered ANOVA-orthogonal **dinucleotide epistasis** weights and Koo–Ploenzke `exp`/`SiLU` activations.
3. **Dilated ResNeXt-SE trunk (`64 → 96 → 128`):** Three pre-activation grouped ResNeXt stages with dilations `(1, 2, 4)` and mask-aware max + average downsampling build local motif combinations.
4. **Asymmetric Relative-Position Transformer + Multi-Query Readout:** A Pre-LN Transformer with asymmetric learned relative position biases (`75` tokens) and SwiGLU models directional motif-pair spacing and orientation grammar, followed by 8 learned cross-attention readout queries fused with masked global pooling, fragment length, and per-fold affine calibration.

See [docs/architecture.md](docs/architecture.md) for the full Mermaid diagram, encoding rules, and calibration equations.

---

## Verified Benchmarks

Evaluated head-to-head on all four **GSE301246 K562** validation benchmarks against both the official published 5-fold pretrained PARM ensemble (`pretrained_parm_ens`, 5 × 742,251 params) and a matched-split clean-room PARM re-implementation (`cleanroom_parm_f0`). All metrics are taken directly from verified evaluation outputs; see [docs/benchmarks.md](docs/benchmarks.md) for full tables, per-promoter ISM breakdowns, and 5,000-resample clustered bootstrap CIs.

| Benchmark (GSE301246 K562) | Metric | **Helixa K562 (5-fold, 517k/fold)** | Pretrained PARM (5-fold, 742k/fold) | Delta (Helixa − PARM) |
| --- | --- | ---: | ---: | ---: |
| **1. Held-out Test (`v2_MH4_test`, 771,323 frags)** | Fragment Pearson *r* | **0.87225** | 0.83557 | **+0.03668** (*p* = 0.0) |
| | Fragment Spearman *ρ* | **0.76434** | 0.72794 | **+0.03640** |
| | Fragment RMSE | **0.94322** | 1.05861 | **−0.11539** |
| | Feature-aggregated *r* (6,259 feats) | **0.91477** | 0.88679 | **+0.02798** (*p* = 0.0) |
| | Promoter sense+ *r* (4,853 promoters, ≥5 frags) | **0.94588** | 0.91875 | **+0.02713** |
| **2. Saturated Mutagenesis ISM (10 promoters)** | Mean Pearson *r* (wins 8/10) | **0.41760** | 0.39852 | **+0.01908** |
| **3. Motif Insertion Grammar (3,600 oligos)** | Overall Pearson *r* | **0.42143** | 0.16598 | **+0.25545** |
| | Positional grammar mean *r* (228 profiles) | **0.34167** | 0.24313 | **+0.09854** |
| **4. Synthetic Promoters (889 constructs)†** | All constructs Spearman *ρ* | **0.77267** | 0.73870 | **+0.03397** |
| | Short 70 bp Spearman *ρ* / Pearson *r* | **0.82644** / **0.73942** | 0.77142 / 0.73762 | **+0.05502** / +0.00180 |
| | Long 232 bp Spearman *ρ* | **0.87061** | 0.84072 | **+0.02989** |

> † *Note on Benchmark 4:* Raw GEO Long-232bp target values in `GSE301246_Synthetic_Promoter_Libraries_Small_and_Large_Data.txt.gz` contain `±inf` entries, making unfiltered Pearson *r* undefined (`NaN`) across all models. Rank-based Spearman *ρ* is unaffected and is reported alongside verified Short-70bp Pearson *r* (published PARM file column achieves *ρ* = `0.69817` All / `0.76709` Short / `0.84884` Long). On a strictly matched 1-fold `v2_MH4` split, `Helixa fold 0` also outperforms `cleanroom_parm_f0` on fragment *r* (`0.85910` vs. `0.85627`, +0.00283, clustered bootstrap *p* = 0.004).

---

## Installation

### Option 1: `pixi` (Recommended)

```bash
git clone https://github.com/allthingsgenome/helixa.git
cd helixa
pixi install
pixi run helixa --help
pixi run check
```

### Option 2: `pip`

```bash
pip install git+https://github.com/allthingsgenome/helixa.git
# Or editable development install:
git clone https://github.com/allthingsgenome/helixa.git
cd helixa
pip install -e ".[dev]"
```

Requires Python `>=3.11` and PyTorch `>=2.3`. Pretrained weights download automatically on first use from Hugging Face Hub (`allthingsgenome/helixa-k562`, ~10 MB total for all 5 folds) and cache locally via `huggingface_hub`.

---

## Quick Start

### Python API

```python
from helixa import HelixaEnsemble, compute_ism, plot_ism

# 1. Load the 5-fold K562 ensemble (auto-downloads safetensors from Hugging Face)
model = HelixaEnsemble.from_pretrained("k562")

# 2. Zero-shot promoter activity prediction (Log2RPM)
seqs = [
    "GCGCGCGGGGGCGGGGCACACACACTATAAAAGACACACACCAAGATGGCG",
    "CACACACACAGATAAGACACACACACCGGAAGTGACACACACTGACGTCA",
]
preds, fold_preds = model.predict(seqs, return_fold_preds=True)
print("Ensemble predictions:", preds)
print("Fold std:", fold_preds.std(axis=0))

# 3. Exhaustive single-nucleotide ISM + pure-NumPy TF motif scanning
ism = compute_ism(model, seqs[0], header="SYNTH_TATA_SP1_YY1")
print(ism.motif_hits.head())

# 4. Render 3-panel publication figure (PDF, PNG, or SVG)
plot_ism(ism, "synth_promoter_ism.pdf")
```

### Command-Line Interface

```bash
# List available pretrained model aliases
helixa models

# 1. Predict promoter activity from FASTA
helixa predict --input examples/sample_promoters.fa --output preds.tsv --model k562 --include-std

# 2. Score promoter variants (TSV/CSV or VCF + reference FASTA)
helixa score-variants --input variants.vcf --reference-fasta hg38.fa --output scored_variants.tsv

# 3. Run in-silico mutagenesis + motif scanning + publication plots
helixa mutagenesis --input examples/sample_promoters.fa --output ism_out/ --model k562 --plot

# 4. Train a custom model on your own cell type (TSV, CSV, BED+FASTA, CSR, or PARM HDF5)
helixa train --check-cuda
helixa train --train my_hepg2.tsv --output models/hepg2/ --cell-type HepG2 --folds 5 --epochs 12

# 5. Evaluate on a held-out test fold (PARM --predict_test_fold equivalent)
helixa evaluate --input test_fold.bed.gz --reference-fasta hg19.fa.gz \
  --target-col Log2RPM_K562 --model k562 --output eval_k562/
```

### Example ISM & Motif Output

Single-nucleotide *in-silico* mutagenesis of the endogenous 232 bp human **CXCR4** promoter (`chr2:136875708-136875939:-`) produced by `helixa mutagenesis` + `helixa plot` using the 5-fold `k562` ensemble (Pearson *r* = `0.85647` vs. experimental K562 saturated mutagenesis), resolving its canonical **SP1**, **NRF1** (`GCGCATGCGC`), and **TBP/TATA** (`TATAAAAG`) activating motifs:

<p align="center">
  <img src="assets/example_cxcr4_ism.png" alt="Helixa K562 ISM profile of the human CXCR4 promoter" width="900" />
</p>

---

## Documentation

| Guide | Description |
| --- | --- |
| [CLI Reference](docs/cli.md) | All subcommands, flags, output schemas, and PARM-to-Helixa migration cheat-sheet |
| [Python API](docs/python-api.md) | Programmatic inference, variant scoring, ISM, custom motif databases, and training |
| [Architecture](docs/architecture.md) | `HelixaNet` design, Mermaid diagram, encoding rules, and calibration formula |
| [Training & Custom Cell Types](docs/training.md) | Training on TSV/CSV, BED+FASTA, CSR, and PARM HDF5; GPU/AMP tips; exporting bundles |
| [Benchmarks](docs/benchmarks.md) | Complete 4-benchmark K562 evaluation tables, bootstrap CIs, and per-promoter ISM |
| [Publishing Guide](docs/publishing.md) | Exporting `.pt` checkpoints to `safetensors` and publishing to GitHub & Hugging Face |

---

## Citation & License

If you use Helixa in your research, please cite this repository alongside the original PARM study and GSE301246 dataset:

```bibtex
@software{guzman2026helixa,
  author  = {Guzman, Carlos},
  title   = {Helixa: Lightweight fragment-native deep learning for human promoter activity prediction},
  year    = {2026},
  url     = {https://github.com/allthingsgenome/helixa}
}
```

Released under the [MIT License](LICENSE).
