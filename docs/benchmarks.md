# Benchmarks (GSE301246 K562)

All numbers below are taken directly from verified head-to-head evaluation outputs (`head_to_head_results.json`) comparing **Helixa K562** (`run0034_frag`, **517,143 params/fold**) against:
- **Pretrained PARM (`pretrained_parm_ens`)**: Official published Nature (2026) 5-fold K562 weights (`K562_fold0..4.parm`, **742,251 params/fold**).
- **Clean-Room PARM (`cleanroom_parm_f0`)**: Matched-split fold-0 clean-room PARM re-implementation trained on the exact same GSE301246 `v2_MH4` split (`742,251 params`).

---

## Benchmark 1: Held-Out Test Fold (`GSE301246 v2_MH4_test`)

Evaluated on **771,323 fragments** spanning **6,259 genomic features** (`4,853` sense promoters with ≥ 5 fragments).

### Fragment-Level & Aggregated Metrics

| Model | Params/Fold | Frag All *r* | Frag All *ρ* | Frag RMSE | Frag *R²* | Feature *r* (6,259) | Promoter Sense+ *r* (4,853) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Helixa K562 (5-fold ens)** | **517,143** | **0.87225** | **0.76434** | **0.94322** | **0.76030** | **0.91477** | **0.94588** |
| Pretrained PARM (5-fold ens) | 742,251 | 0.83557 | 0.72794 | 1.05861 | 0.69806 | 0.88679 | 0.91875 |
| Helixa K562 (Fold 0) | 517,143 | 0.85910 | 0.75104 | 0.98617 | 0.73797 | 0.90738 | 0.93900 |
| Clean-Room PARM (Fold 0) | 742,251 | 0.85627 | 0.74811 | 0.99594 | 0.73275 | 0.90518 | 0.93618 |
| Pretrained PARM (Fold 0) | 742,251 | 0.82308 | 0.71435 | 1.09496 | 0.67697 | 0.87970 | 0.90910 |

### Strand Breakdown (5-Fold Ensembles)

| Model | Sense+ Frag *r* (387,919) | Sense+ RMSE | Antisense− Frag *r* (383,404) | Antisense− RMSE |
| --- | ---: | ---: | ---: | ---: |
| **Helixa K562 (5-fold ens)** | **0.87605** | **0.97285** | **0.86700** | **0.91225** |
| Pretrained PARM (5-fold ens) | 0.84051 | 1.09362 | 0.82953 | 1.02197 |

### Clustered Paired Bootstrap Significance (5,000 Resamples over 6,259 Feature Clusters)

| Comparison | Level | Δ Pearson *r* | SE | 95% CI | Two-Sided *p* |
| --- | --- | ---: | ---: | --- | ---: |
| Helixa Ens vs. Pretrained PARM Ens | Fragment | **+0.03668** | 0.00115 | `[+0.03449, +0.03893]` | **0.00000** |
| Helixa Ens vs. Pretrained PARM Ens | Feature | **+0.02798** | 0.00200 | `[+0.02411, +0.03201]` | **0.00000** |
| Helixa Fold 0 vs. Clean-Room PARM Fold 0 | Fragment | **+0.00283** | 0.00098 | `[+0.00089, +0.00474]` | **0.00400** |
| Helixa Fold 0 vs. Clean-Room PARM Fold 0 | Feature | +0.00220 | 0.00201 | `[-0.00176, +0.00610]` | 0.27960 |

---

## Benchmark 2: Saturated Mutagenesis ISM (10 Human Promoters)

Evaluated across 5,847 single-nucleotide variants spanning 10 endogenous human promoters (`GSE301246_Saturated_Mutagenesis_Validation_Library_Data.txt.gz`).

### Summary

| Model | Mean Pearson *r* | Median Pearson *r* | Mean Spearman *ρ* |
| --- | ---: | ---: | ---: |
| **Helixa K562 (5-fold ens)** | **0.41760** | 0.41665 | 0.26774 |
| Pretrained PARM (5-fold ens) | 0.39852 | **0.50413** | **0.27628** |
| Helixa K562 (Fold 0) | 0.37067 | 0.41358 | 0.22399 |
| Clean-Room PARM (Fold 0) | 0.35222 | 0.33631 | 0.23589 |
| Pretrained PARM (Fold 0) | 0.37587 | 0.46820 | 0.26000 |

### Per-Promoter Breakdown (5-Fold Ensembles — Helixa Wins 8/10 Promoters on Pearson *r*)

| Promoter | *n* Mutants | Helixa Ens *r* | Pretrained PARM Ens *r* | Helixa Ens *ρ* | Pretrained PARM Ens *ρ* |
| --- | ---: | ---: | ---: | ---: | ---: |
| BACH2 | 583 | **0.18402** | 0.05902 | **0.12840** | 0.02700 |
| BCL6 | 585 | **-0.04041** | -0.07226 | **0.00824** | -0.08025 |
| BCL7A | 585 | 0.34401 | **0.55454** | 0.01055 | **0.46125** |
| BTG2 | 584 | **0.28023** | 0.19777 | **0.21533** | 0.15959 |
| CXCR4 | 585 | **0.85647** | 0.84416 | **0.53620** | 0.48007 |
| IRF8 | 585 | **0.56247** | 0.49545 | **0.45295** | 0.38421 |
| LDLR | 585 | **0.64978** | 0.59244 | **0.41444** | 0.37911 |
| MED16 | 585 | **0.57261** | 0.51280 | 0.32444 | **0.33612** |
| NEAT1 | 585 | **0.27748** | 0.24252 | **0.27091** | 0.22498 |
| TERT | 585 | 0.48929 | **0.55879** | 0.31595 | **0.39068** |

---

## Benchmark 3: Motif Insertion Regulatory Grammar (3,600 Oligos)

Evaluated on `GSE301246_Motif_Insertion_Validation_Library_Data.txt.gz` (3,600 unique constructs; 228 promoter × motif positional insertion profiles for `NFYA`, `NRF1`, `SP1`, and `YY1`).

| Model | Overall *r* | Overall *ρ* | Positional Grammar Mean *r* (228 profiles) | Positional Median *r* | Positional Mean *ρ* |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Helixa K562 (5-fold ens)** | **0.42143** | **0.43414** | **0.34167** | **0.36893** | **0.25647** |
| Pretrained PARM (5-fold ens) | 0.16598 | 0.22711 | 0.24313 | 0.25452 | 0.19396 |
| Helixa K562 (Fold 0) | 0.38500 | 0.41241 | 0.28412 | 0.34431 | 0.21554 |
| Clean-Room PARM (Fold 0) | 0.40912 | 0.39638 | 0.31043 | 0.34578 | 0.26736 |
| Pretrained PARM (Fold 0) | 0.15723 | 0.18675 | 0.21454 | 0.26891 | 0.17727 |

---

## Benchmark 4: Synthetic Promoters (889 Constructs)

Evaluated on `GSE301246_Synthetic_Promoter_Libraries_Small_and_Large_Data.txt.gz` (455 short 70 bp + 434 long 232 bp constructs), alongside the published PARM prediction column distributed in the GEO file (`published_parm_file_col`).

| Model | All (889) Spearman *ρ* | Short 70 bp (455) Spearman *ρ* | Short 70 bp (455) Pearson *r* | Long 232 bp (434) Spearman *ρ* |
| --- | ---: | ---: | ---: | ---: |
| **Helixa K562 (5-fold ens)** | **0.77267** | **0.82644** | 0.73942 | **0.87061** |
| Pretrained PARM (5-fold ens) | 0.73870 | 0.77142 | 0.73762 | 0.84072 |
| Published PARM File Column | 0.69817 | 0.76709 | 0.74173 | 0.84884 |
| Helixa K562 (Fold 0) | 0.74327 | 0.81375 | 0.73264 | 0.82575 |
| Clean-Room PARM (Fold 0) | 0.74846 | 0.80137 | **0.74996** | 0.83069 |
| Pretrained PARM (Fold 0) | 0.73128 | 0.76244 | 0.73084 | 0.83393 |

> **Transparency Note:** The raw GEO `synthetic.promoters.long.232bp` target column contains `±inf` entries (from zero-count log ratios in the released supplement), which causes unfiltered Pearson *r* (`All` and `Long 232 bp`) to evaluate to `NaN` identically across all models. Rank-based Spearman *ρ* handles `±inf` cleanly without dropping constructs and is therefore reported across all subsets alongside verified Short-70bp Pearson *r*.
