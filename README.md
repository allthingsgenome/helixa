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

Helixa is an open-source PyTorch package, CLI, and `safetensors` model family for quantitative human promoter activity modeling. Built on the fragment-native `HelixaNet` architecture (**517,143 parameters per fold** — 30% smaller than [PARM](https://github.com/vansteensellab/PARM)), Helixa delivers zero-shot promoter activity prediction, variant effect scoring (SNVs & indels from TSV or VCF), batched *in-silico* mutagenesis (ISM) with a zero-dependency pure-NumPy TF motif scanner, publication-ready plotting, and multi-format custom training (`TSV`/`CSV`, `BED`+`FASTA`, pre-encoded CSR `.npy`, and PARM `.hdf5`).

---

## Table of Contents

| Section | Contents |
| --- | --- |
| [**Overview**](#overview) | Key capabilities, PARM parity, and `safetensors` / Hugging Face release design |
| [**Verified Benchmarks**](#verified-benchmarks) | Head-to-head K562 evaluation against PARM across 4 GSE301246 validation suites |
| [**Installation**](#installation) | Recommended `pixi` workflow and standard `pip` installation |
| [**Quick Start**](#quick-start) | Python API and CLI examples for `predict`, `score-variants`, `mutagenesis`, `plot`, and `train` |
| [**Architecture**](#architecture) | Summary of `HelixaNet` (dinucleotide epistasis stem, dilated ResNeXt-SE, RelPos Transformer) |
| [**Documentation**](#documentation) | [CLI Reference](docs/cli.md) · [Python API](docs/python-api.md) · [Architecture](docs/architecture.md) · [Training](docs/training.md) · [Benchmarks](docs/benchmarks.md) · [Publishing](docs/publishing.md) |
| [**Citation & License**](#citation--license) | Citing Helixa and PARM, MIT License |

---

## Overview

- **Higher accuracy with 30% fewer parameters:** Each `HelixaNet` fold uses **517,143 parameters** (vs. 742,251 in PARM) while improving held-out K562 fragment Pearson *r* by **+0.03668** (`0.87225` vs. `0.83557`, clustered bootstrap *p* = 0.0), promoter-level *r* to **0.94588**, and synthetic promoter Spearman *ρ* up to **0.87061**.
- **Modern ML model distribution:** Weights ship as verified `safetensors` shards on Hugging Face Hub (`allthingsgenome/helixa-k562`) with SHA-256 checksums, explicit per-fold calibration metadata in `config.json`, and zero-config loading via `HelixaEnsemble.from_pretrained("k562")`.
- **Full PARM-parity toolkit + modern extras:**
  - **Zero-shot prediction** (`helixa predict`) and test-fold evaluation (`--predict-test-fold` / `helixa evaluate`).
  - **Zero-shot variant effect scoring** (`helixa score-variants`) for SNVs and indels from TSV/CSV or VCF + reference FASTA.
  - **Batched *in-silico* mutagenesis & TF motif scanning** (`helixa mutagenesis`) powered by a pure-NumPy vectorized PWM scanner supporting any MEME or JASPAR motif file plus a bundled curated human core promoter TF panel (zero external binaries like MOODS required).
  - **Publication-ready visualization** (`helixa plot`) rendering 3-panel ISM importance, base-contribution, motif-span, and mutation-heatmap figures in PDF, PNG, or SVG.
  - **Multi-format reproducible training** (`helixa train`) for new cell types or stimulus conditions across TSV/CSV, BED+FASTA, CSR `.npy`, and PARM `.hdf5`, with automatic GPU AMP (`bf16` / `fp16` + `GradScaler` / CPU `fp32`), EMA + BatchNorm resync, post-training affine calibration, and diagnostic plots.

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

---

## Architecture

`HelixaNet` is a compact, fragment-native hybrid CNN–Transformer engineered for unaligned variable-length promoter fragments up to 600 bp (wrapped with 5′ `CAGTGAT` and 3′ `CACGACG` adaptors and centered zero-padding):

1. **Multi-Scale Hybrid Stem (`k = 7, 11, 15`)**: 50/50 reverse-complement-shared and strand-directional filters augmented with triple-centered ANOVA-orthogonal **dinucleotide epistasis** weights and Koo–Ploenzke `exp`/`SiLU` activations.
2. **3-Stage Pre-Activation Grouped ResNeXt-SE Dilated Trunk (`64 → 96 → 128`)**: Dilations `(1, 2, 4)` with strict mask-aware max/average downsampling and mask-aware Squeeze-and-Excitation gating so padded tokens never leak into valid activations.
3. **Asymmetric Relative-Position Transformer + SwiGLU**: Captures directional motif-pair spacing and orientation grammar across `L/8 = 75` tokens with strict key-padding masks.
4. **Mask-Aware Multi-Query Cross-Attention Readout**: 8 learned readout queries fused with masked global max/mean pooling and `log(valid_len / seq_len)`, followed by post-training per-fold affine calibration.

See [docs/architecture.md](docs/architecture.md) for full details and diagrams.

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
