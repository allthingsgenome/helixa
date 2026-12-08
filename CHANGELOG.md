# Changelog

All notable changes to **Helixa** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.2] - 2026-12-08

### Performance

Implemented 36 result-preserving performance optimizations across every Helixa subsystem with zero changes to model architecture (`517,143` params/fold, `266` `state_dict` keys), public API signatures, or pretrained `safetensors` weight compatibility.

- **Package & CLI Startup (`__init__.py`, `_constants.py`, `cli.py`, `hub.py`)**
  - Extracted torch-free biological/encoding constants into `_constants.py` and deferred `huggingface_hub` import inside `hub.py`.
  - Converted top-level `helixa/__init__.py` to PEP 562 lazy module exports (`__getattr__` / `__dir__`, preserving all 49 `__all__` symbols).
  - Moved heavy scientific imports (`torch`, `matplotlib`, `pandas`, `scipy`, `h5py`) into CLI subcommand bodies and inspected `config.json` / `.pt` metadata directly in `helixa models --inspect` without instantiating `HelixaNet` or loading weights.
- **DNA Encoding & Export I/O (`encoding.py`, `export.py`)**
  - Replaced character-by-character `reverse_complement` with C-level `bytes.translate` + `[::-1]`.
  - Added vectorized equal-length ASCII fast path in `pad_codes_centered`, fused `encode_validated_seqs_centered`, device-cached `get_onehot_table`, `uint8` equality-broadcast `codes_to_onehot`, and buffered `write_fasta`.
  - Reused a single `HelixaNet` architecture validator in `export_checkpoints_to_hf_bundle`, serialized via in-memory `safetensors.torch.save` with single-pass SHA-256 hashing, and adopted `hashlib.file_digest`.
- **Dataset Loaders & Batching (`data.py`)**
  - Added column projection (`usecols`) and single-`bytearray` encoding in `load_tsv_dataset`.
  - Replaced line-by-line FASTA parsing with a chunked binary state machine (`_load_reference_chrom_codes`).
  - Vectorized chromosome grouping (`np.unique`) and per-chromosome reverse complement in `load_bed_fasta_dataset`.
  - Added slab-vectorized HDF5→CSR conversion (`_onehot_matrix_to_csr` / `load_parm_hdf5`), zero-copy `subset_bundle` / `concatenate_bundles`, and `.tolist()` + `return_targets` / `subset_indices` views in `BatchedCSRFragmentDataset`.
- **Model Inference & Ensemble Execution (`model.py`)**
  - Added version- and lifecycle-checked eval caching (`_EvalCacheModule`, invalidated on `train()`, `_apply()`, `_load_from_state_dict()`, and tensor `_version`/`data_ptr`/autocast/grad guards).
  - Added eval-time fp32 Conv+BN and LayerScale folding (automatically bypassed under CUDA AMP and autograd), in-place inference `_stem_activation_inplace`, precomputed mask statistics, and cached attention relative biases / readout queries.
  - Shared stem/dinucleotide precomputation (`_precompute_inputs` / `_forward_precomputed`) across ensemble folds under `@torch.inference_mode()` in `HelixaEnsemble.predict_codes`.
- **Training & Evaluation (`train.py`, `eval.py`)**
  - Fused ~130 per-parameter EMA updates per step into two `torch._foreach_mul_` / `torch._foreach_add_` calls, deferred per-batch loss host syncs to an on-device accumulator (MPS-safe `float32` on Apple Silicon, `float64` on CPU/CUDA), reused persistent validation `DataLoader` workers and CPU `best_state` buffers, vectorized `_assign_kfold_indices` via `searchsorted`, and eliminated K-fold CSR dataset copies via index views.
  - Shared ensemble precompute with a single D2H sync in `predict_csr_ensemble`, accelerated `paired_cluster_bootstrap_pearson` via chunked `np.bincount` + BLAS `dgemm`, replaced metric passes with 4 BLAS `ddot` calls (`compute_regression_metrics`) and `np.bincount` feature aggregation, and enabled `compresslevel=1` for `.tsv.gz` exports.
- **Prediction, Variant Scoring, Motifs, ISM & Plotting (`predict.py`, `motifs.py`, `ism.py`, `plot.py`)**
  - Added `.fai` random-access + VCF-filtered binary contig streaming in `_load_vcf_variants`, sequence deduplication in `score_variants`, columnar `usecols` + `zip(...)` tabular variant loading, and single-pass sequence encoding in `predict_sequences`.
  - Added width-grouped BLAS `dgemm` PWM motif scanning (`CompiledMotifSet` / `compile_motifs`) with active-window skipping, deterministic tie-breaking, vectorized importance calculation, and `@lru_cache` bundled motifs.
  - Vectorized ISM mutant generation/finalization, added cross-sequence super-batching in `run_mutagenesis_fasta`, direct streaming `compresslevel=1` gzip in `save_ism_result`, and explicit dtypes in `load_ism_dir`.
  - Lazy-loaded Matplotlib in `plot.py`, cached the diverging colormap and `FontProperties`, and replaced per-base `ax.bar` artist loops with masked `PolyCollection` geometry.

### Added

- Reusable head-to-head parity and speedup benchmark harness (`scripts/benchmark_speedups.py`).
- Controlled same-GPU single-fold A/B benchmark (`scripts/benchmark_fold_ab.py`, supporting local and Google Colab A100/L4 execution).
- Full 5-fold K562 GSE301246 training & PARM head-to-head benchmark (`scripts/benchmark_k562_training.py`) and resumable Google Colab A100 orchestrator (`scripts/run_k562_benchmark_colab.py`).
- Comprehensive unit, edge-case, and numerical parity tests across all optimized subsystems (65 tests).

### Verified Speedup & Parity Benchmarks

#### 1. CPU, CLI & Downstream Parity Benchmarks (`main` vs Optimized, `hf_release/helixa-k562`)

Measured via `scripts/benchmark_speedups.py` on Linux CPU (Python 3.12.16, PyTorch 2.15.0; **24/24 parity checks PASS**):

| Workload | Baseline `main` (ms) | Optimized (ms) | Speedup | Max Diff |
| :--- | ---: | ---: | ---: | --- |
| `import helixa` | 2,481.4 | 19.7 | **125.84×** | `0.0` (exact) |
| `import helixa.cli` | 2,657.6 | 79.5 | **33.43×** | `0.0` (exact) |
| `load_vcf_50_on_5mb_ref` (`.fai`) | 15.9 | 0.5 | **29.84×** | `0.0` (bit-exact) |
| `scan_motifs_400x600_5seq` (compiled) | 211.7 | 10.2 | **20.69×** | `3.55e-15` |
| `reverse_complement_5k` | 45.1 | 2.6 | **17.14×** | `0.0` (bit-exact) |
| `cli: helixa models` | 2,425.1 | 149.9 | **16.18×** | `0.0` (exact) |
| `cli: models --inspect k562` | 2,440.2 | 158.8 | **15.36×** | `0.0` (exact) |
| `scan_motifs_400x600_cold` | 43.0 | 6.9 | **6.19×** | `3.55e-15` |
| `codes_to_onehot_50x128` | 13.7 | 2.7 | **5.08×** | `0.0` (bit-exact) |
| `pad_codes_centered_2k` | 4.7 | 1.4 | **3.25×** | `0.0` (bit-exact) |
| `load_tsv_20k_wide` | 104.3 | 32.2 | **3.24×** | `0.0` (bit-exact) |
| `k562_5fold_score_variants_100` | 816.9 | 277.2 | **2.95×** | `2.62e-07` |
| `plot_ism_600bp_png` | 581.2 | 234.5 | **2.48×** | valid PNG |
| `paired_bootstrap_k2k_r1k` | 23.0 | 10.3 | **2.23×** | exact rounded |
| `subset_bundle_15k` | 8.2 | 4.0 | **2.02×** | `0.0` (bit-exact) |
| `k562_5fold_evaluate_128` | 864.5 | 502.2 | **1.72×** | `1.55e-06` |
| `load_parm_hdf5_2k` | 35.9 | 21.8 | **1.64×** | `0.0` (bit-exact) |
| `load_bed_fasta_30k` | 95.8 | 63.2 | **1.52×** | `0.0` (bit-exact) |
| `batched_csr_epoch_30k` | 16.4 | 12.0 | **1.37×** | `0.0` (bit-exact) |
| `k562_5fold_ism_sample_fa` | 3,124.8 | 2,356.2 | **1.33×** | `7.99e-07` |
| `k562_5fold_predict_32` | 129.9 | 101.8 | **1.28×** | `6.61e-06` |
| `compute_regression_metrics_100k` | 27.5 | 21.6 | **1.27×** | exact rounded |

#### 2. Controlled Same-GPU Single-Fold A/B Benchmark (`NVIDIA A100-SXM4-40GB`)

Measured via `scripts/benchmark_fold_ab.py` on GSE301246 Fold 0 (`train=3,100,291`, `val=761,658`, `test=771,323`, PyTorch `2.14.1+cu130`, `bfloat16` AMP):

| Phase | Baseline `main` (s) | Optimized (s) | Same-GPU Speedup | Time Saved |
| :--- | ---: | ---: | ---: | ---: |
| BED + FASTA Load (`fold0`, 762k frags) | 81.73 | 35.92 | **2.27×** | +45.8s (−56.0%) |
| 5,000-Resample Clustered Bootstrap (6,259 clusters) | 0.80 | 0.37 | **2.13×** | +0.4s (−53.1%) |
| Held-Out Test Eval (1-fold, 771k frags) | 39.26 | 30.08 | **1.30×** | +9.2s (−23.4%) |
| Held-Out Test Eval (5-fold `helixa-k562`, 771k frags) | 150.16 | 120.11 | **1.25×** | +30.1s (−20.0%) |
| Warm 5-Fold `predict_csr_ensemble` | 136.47 | 112.45 | **1.21×** | +24.0s (−17.6%) |
| Steady-State Validation Inference / Epoch (762k frags) | 26.89 | 22.45 | **1.20×** | +4.5s (−16.5%) |
| Steady-State Train Loop / Epoch (3.10M frags) | 467.97 | 461.93 | **1.01×** | +6.0s (−1.3%) |
| Steady-State Full Epoch (`bfloat16` GPU-bound) | 497.00 | 486.60 | **1.02×** | +10.4s (−2.1%) |

#### 3. Full 5-Fold K562 GSE301246 Retraining Verification (Colab A100)

Trained all 5 K562 folds (`517,143` params/fold, 12 epochs, 8h 15m total vs 19h 38m on prior L4 run — **2.40× combined**: `2.35×` A100 vs L4 hardware × `1.02×` software on training). **All 8/8 parity and PARM acceptance gates PASSED**:

- **Live 5-decimal inference parity on published `hf_release/helixa-k562` (771,323 test frags):** Frag *r* = `0.87225` (docs: `0.87225`), Frag *ρ* = `0.76434` (docs: `0.76434`), Feature *r* = `0.91476` (docs: `0.91477`), Promoter Sense+ *r* = `0.94587` (docs: `0.94588`).
- **Retrained 5-fold ensemble vs Pretrained PARM (742,251 params/fold):**
  - Held-out test fold: Frag *r* **`0.87299`** vs `0.83557` (**`+0.03742`**, clustered bootstrap *p* = `0.00000`), Frag RMSE **`0.94064`** vs `1.05861`, Feature *r* **`0.91610`** vs `0.88679` (**`+0.02931`**, *p* = `0.00000`), Promoter Sense+ *r* **`0.94721`** vs `0.91875`.
  - Fold 0 vs Clean-Room PARM Fold 0: Frag *r* **`0.86012`** vs `0.85627` (**`+0.00385`**).
  - Downstream suites: ISM mean *r* **`0.41994`** (PARM `0.39852`), Motif Insertion overall *r* **`0.42531`** / positional *r* **`0.35334`** (PARM `0.16598` / `0.24313`), Synthetic Promoters All *ρ* **`0.77144`** (PARM `0.73870`).

---

## [0.1.1] - 2026-12-07

- Published initial `helixa` release, 5-fold K562 Hugging Face `safetensors` bundle (`allthingsgenome/helixa-k562`), CLI (`predict`, `variants`, `mutagenesis`, `plot`, `train`, `evaluate`, `export`, `models`, `fetch-motifs`), and GSE301246 benchmarks.
