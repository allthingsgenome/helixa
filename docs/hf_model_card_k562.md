---
license: mit
library_name: helixa
tags:
  - biology
  - genomics
  - promoter-activity
  - mpra
  - k562
  - dna
  - regulatory-genomics
  - pytorch
  - safetensors
datasets:
  - GSE301246
---

# Helixa K562 (`allthingsgenome/helixa-k562`)

<p align="center">
  <img src="assets/logo.png" alt="helixa" width="460" />
</p>

**Helixa K562** is a 5-fold cross-validation ensemble of **`HelixaNet`** (**517,143 parameters per fold**, `safetensors` format) trained on the human K562 promoter MPRA dataset (**GSE301246 `v2_MH4`**). It predicts quantitative human promoter activity (`Log2RPM`), scores non-coding promoter variants (SNVs and indels), and performs nucleotide-resolution *in-silico* mutagenesis (ISM) with TF motif scanning.

- **Code & CLI Repository:** [github.com/allthingsgenome/helixa](https://github.com/allthingsgenome/helixa)
- **License:** MIT
- **Architecture:** Multi-scale `k=7/11/15` hybrid RC+directional stem with triple-centered ANOVA-orthogonal dinucleotide epistasis, 3-stage mask-aware dilated PreAct Grouped ResNeXt-SE trunk, Asymmetric Relative-Position Transformer + SwiGLU, and Mask-Aware Multi-Query Cross-Attention readout.

---

## Quick Start

### Install

```bash
pip install git+https://github.com/allthingsgenome/helixa.git
```

### Python API

```python
from helixa import HelixaEnsemble, compute_ism, plot_ism

# Auto-downloads all 5 safetensors folds + calibration config
model = HelixaEnsemble.from_pretrained("k562")
# Equivalent explicit Hugging Face repo ID:
# model = HelixaEnsemble.from_pretrained("allthingsgenome/helixa-k562")

preds = model.predict([
    "GCGCGCGGGGGCGGGGCACACACACTATAAAAGACACACACCAAGATGGCG",
    "CACACACACAGATAAGACACACACACCGGAAGTGACACACACTGACGTCA",
])
print(preds)

# Single-nucleotide ISM + pure-NumPy TF motif scan + publication figure
ism = compute_ism(model, "GCGCGCGGGGGCGGGGCACACACACTATAAAAGACACACACCAAGATGGCG", header="PROM1")
print(ism.motif_hits.head())
plot_ism(ism, "prom1_ism.pdf")
```

### CLI

```bash
helixa predict --input promoters.fa --output preds.tsv --model k562 --include-std
helixa score-variants --input variants.vcf --reference-fasta hg38.fa --output scored.tsv --model k562
helixa mutagenesis --input promoters.fa --output ism_out/ --model k562 --plot
```

### Example Output: Human `CXCR4` Promoter ISM

Single-nucleotide *in-silico* mutagenesis of the endogenous 232 bp human **CXCR4** promoter (`chr2:136875708-136875939:-`, Pearson *r* = `0.85647` vs. experimental K562 saturated mutagenesis) rendered with `helixa plot`, highlighting its canonical **SP1**, **NRF1** (`GCGCATGCGC`), and **TBP/TATA** (`TATAAAAG`) regulatory elements:

![Helixa K562 ISM profile of the human CXCR4 promoter](assets/example_cxcr4_ism.png)

---

## Verified Benchmark Results (GSE301246 K562)

Head-to-head comparison against the official 5-fold pretrained PARM ensemble (`742,251 params/fold`, Nature 2026):

| Benchmark | Metric | **Helixa K562 (5-fold, 517k/fold)** | Pretrained PARM (5-fold, 742k/fold) | Delta |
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

> † Raw GEO Long-232bp synthetic promoter targets include `±inf` entries causing unfiltered Pearson *r* to be `NaN` for all models; Spearman *ρ* is unaffected and is reported across all subsets alongside verified Short-70bp Pearson *r*. On a strictly matched 1-fold `v2_MH4` split, Helixa fold 0 also beats a clean-room PARM re-implementation (`0.85910` vs. `0.85627`, *p* = 0.004).

---

## Model Files & Per-Fold Calibration

All weights are stored in `safetensors` format with SHA-256 checksums in `checksums.sha256` and exact affine calibration parameters (`y_hat = cal_a * (raw * y_std + y_mean) + cal_b`) in `config.json`:

| Fold | File | Best Epoch | Val Pearson *r* | `y_mean` / `y_std` | `cal_a` / `cal_b` |
| --- | --- | ---: | ---: | --- | --- |
| 0 | `fold0.safetensors` | 12 | 0.85994 | `2.746344` / `1.917748` | `0.976504` / `0.168583` |
| 1 | `fold1.safetensors` | 11 | 0.85845 | `2.736588` / `1.908863` | `0.969163` / `0.182658` |
| 2 | `fold2.safetensors` | 11 | 0.85485 | `2.744648` / `1.916042` | `0.967906` / `0.190071` |
| 3 | `fold3.safetensors` | 12 | 0.86340 | `2.733485` / `1.909140` | `0.968684` / `0.177761` |
| 4 | `fold4.safetensors` | 12 | 0.85780 | `2.737459` / `1.911490` | `0.972418` / `0.178227` |

---

## Intended Use & Limitations

- **Intended use:** Quantitative prediction of episomal human promoter activity in K562 erythroleukemia cells, prioritization of candidate promoter variants, and nucleotide-resolution motif grammar discovery.
- **Limitations:** Trained specifically on K562 episomal MPRA fragments (up to 600 bp wrapped with `CAGTGAT`/`CACGACG` adaptors). Cell-type-specific activity in other lineages (e.g. HepG2, MCF7, neurons) or long-range distal enhancer–promoter looping (> 600 bp) is not captured by K562 weights alone; use `helixa train` to train models for additional cell types or assays.

---

## Citation

```bibtex
@software{guzman2026helixa,
  author  = {Guzman, Carlos},
  title   = {Helixa: Lightweight fragment-native deep learning for human promoter activity prediction},
  year    = {2026},
  url     = {https://github.com/allthingsgenome/helixa}
}
```
