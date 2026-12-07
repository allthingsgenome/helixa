# Training Custom Cell-Type Models

Helixa trains out-of-the-box on any human (or non-human) promoter activity / MPRA dataset across four native input formats, producing a checksummed Hugging Face `safetensors` bundle ready for `HelixaEnsemble.from_pretrained(...)`.

---

## Supported Input Formats

| Format | Flag (`--format`) | Expected Structure |
| --- | --- | --- |
| **TSV / CSV** (plain or `.gz`) | `tsv` / `csv` (or `auto`) | Columns `sequence` and `activity` (customizable via `--seq-col`, `--target-col`, optional `--feat-col` for group-aware CV) |
| **BED + Reference FASTA** (plain or `.gz`) | `bed` (or `auto`) | Standard GSE301246 `v2_MH4` BED (`chr`, `start`, `end`, `strand`, `Log2RPM_<CELL_TYPE>`, optional `FEAT`, `FEATsense`, `FEATtype`) + reference genome FASTA (`--reference-fasta`) |
| **Pre-encoded CSR `.npy` dir** | `csr` (or `auto` on dir) | `{split}_seq.npy`, `{split}_offsets.npy`, `{split}_targets.npy` (plus optional `_feat_ids.npy`, `_sense.npy`, `_feattype.npy`) |
| **PARM HDF5** (`.h5` / `.hdf5`) | `hdf5` (or `auto`) | One-hot `(N, 4, L)` / `(N, L, 4)` or string `sequences` dataset + activity dataset (`y`, `activity`, or `<CELL_TYPE>`) |

Rows with `NaN` or `±inf` target values, missing chromosomes, or out-of-bounds BED coordinates are automatically filtered with a clear logged summary.

---

## Training on Other Cell Types in GSE301246

The GSE301246 `v2_MH4` BED files include **7 baseline cell types** (`HEK293`, `HCT116`, `HepG2`, `K562`, `LNCaP`, `MCF7`, `U2OS`) and **6 stimulus conditions** (`K562_HeatShock`, `HepG2_Nutlin3a`, `K562_PMA`, plus controls) as `Log2RPM_*` columns. Simply point `--target-col` and `--cell-type` at the desired column:

```bash
# Train fold 0 on HepG2
helixa train \
  --train GSE301246_v2_MH4_fold1.bed.gz \
  --train GSE301246_v2_MH4_fold2.bed.gz \
  --train GSE301246_v2_MH4_fold3.bed.gz \
  --train GSE301246_v2_MH4_fold4.bed.gz \
  --val GSE301246_v2_MH4_fold0.bed.gz \
  --reference-fasta hg19.fa.gz \
  --target-col Log2RPM_HepG2 \
  --cell-type HepG2 \
  --fold 0 \
  --epochs 12 \
  --output models/helixa-hepg2-fold0
```

Or run a complete 5-fold group-aware cross-validation ensemble from a single TSV/CSV table:

```bash
helixa train \
  --train my_promoter_mpra.tsv.gz \
  --seq-col sequence \
  --target-col log2_activity \
  --feat-col gene_id \
  --cell-type MyCellType \
  --folds 5 \
  --epochs 12 \
  --output models/helixa-mycelltype
```

When `--feat-col` is provided, `train_kfold` splits strictly by feature/gene group so overlapping fragments from the same promoter never leak across train and validation folds.

---

## GPU & Mixed-Precision (AMP) Portability

Run `helixa train --check-cuda` before starting a long training job to inspect PyTorch device detection and automatic mixed-precision selection:

- **NVIDIA Ampere / Ada / Hopper (`A100`, `L4`, `H100`, `G4`):** Automatically uses `torch.bfloat16` autocast (no gradient scaling overhead).
- **Older NVIDIA GPUs (`T4 sm_75`, `V100`):** Automatically falls back to `torch.float16` autocast + `torch.amp.GradScaler`.
- **CPU / Apple Silicon MPS:** Cleanly disables CUDA AMP and runs in `float32`.

---

## Training Outputs

Every training run writes a self-contained directory loadable directly via `HelixaEnsemble.from_pretrained(output_dir)`:

```text
models/helixa-mycelltype/
├── config.json                              # Architecture + per-fold calibration + SHA-256 digests
├── checksums.sha256                         # Verifiable SHA-256 checksums for all fold weights
├── fold0.safetensors .. fold4.safetensors   # Safe, zero-pickle model weights
├── history_fold0.json .. history_fold4.json # Per-epoch loss, Pearson r, Spearman rho, RMSE, LR
├── kfold_summary.json                       # Aggregate cross-validation summary
└── performance_stats/
    ├── fold0_loss_per_epoch.png             # Train loss & val Pearson r / RMSE curves
    └── fold0_validation_scatter.png         # Observed vs. predicted density scatter
```
