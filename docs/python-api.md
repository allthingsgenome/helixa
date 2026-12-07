# Python API Guide

All primary classes and functions are re-exported directly from the top-level `helixa` package.

---

## Loading Pretrained Models

```python
from helixa import HelixaEnsemble, HelixaModel

# Load the full 5-fold K562 ensemble (alias -> allthingsgenome/helixa-k562)
ens = HelixaEnsemble.from_pretrained("k562")

# Load directly by Hugging Face repo ID or local directory
ens_hub = HelixaEnsemble.from_pretrained("allthingsgenome/helixa-k562", device="auto")
ens_local = HelixaEnsemble.from_pretrained("./models/my-hepg2-ensemble", device="cpu")

# Load a subset of folds or a single calibrated fold
ens_fast = HelixaEnsemble.from_pretrained("k562", folds=[0, 1])
fold0 = HelixaModel.from_pretrained("k562", fold=0)
```

---

## Zero-Shot Prediction

```python
from helixa import HelixaEnsemble, predict_fasta, predict_sequences

ens = HelixaEnsemble.from_pretrained("k562")

# Raw numpy array predictions
preds = ens.predict(["TATAAAGGGCCGGGCGGGGCCGCGC", "ACCGGAAGTGGCCAATCAG"])

# Ensemble mean + per-fold predictions (shape: [n_folds, n_seqs])
mean_preds, fold_preds = ens.predict(
    ["TATAAAGGGCCGGGCGGGGCCGCGC", "ACCGGAAGTGGCCAATCAG"],
    batch_size=512,
    return_fold_preds=True,
)

# Structured PARM-compatible DataFrame
df = predict_sequences(ens, ["TATAAAGGGCCGGGCGGGGCCGCGC"], headers=["P1"], include_fold_std=True)

# Directly from FASTA / FASTA.gz
df_fa = predict_fasta(ens, "examples/sample_promoters.fa", output_path="preds.tsv", include_fold_std=True)
```

---

## Zero-Shot Variant Effect Scoring

```python
from helixa import HelixaEnsemble, score_variants

ens = HelixaEnsemble.from_pretrained("k562")

# From TSV/CSV (supports either ref_seq/alt_seq or sequence/pos/ref/alt)
df_tsv = score_variants(ens, "variants.tsv", output_path="scored.tsv")

# From VCF + reference genome FASTA (supports SNVs, insertions, deletions, multi-allelics)
df_vcf = score_variants(
    ens,
    "variants.vcf.gz",
    reference_fasta="hg38.fa.gz",
    window_size=232,
    output_path="scored_vcf.tsv",
)
print(df_vcf[["id", "ref_activity", "alt_activity", "delta_activity", "delta_std"]].head())
```

---

## In-Silico Mutagenesis (ISM) & Motif Scanning

```python
from helixa import (
    HelixaEnsemble,
    compute_ism,
    load_motifs,
    plot_ism,
    run_mutagenesis_fasta,
)

ens = HelixaEnsemble.from_pretrained("k562")

# Load bundled core human promoter TF panel (16 canonical TFs) or custom MEME/JASPAR file
motifs = load_motifs()  # or load_motifs("JASPAR2024_CORE_vertebrates.meme")

# Single sequence ISM (single batched forward pass for all 3*L + 1 mutants)
res = compute_ism(
    ens,
    sequence="GCGCGCGGGGGCGGGGCACACACACTATAAAAGACACACACCAAGATGGCG",
    header="MY_PROMOTER",
    motifs=motifs,
    pwm_rel_threshold=0.75,
    min_abs_effect=0.05,
)
print("WT activity:", res.ref_activity)
print("Delta matrix shape:", res.delta_matrix.shape)  # (L, 4) for A, C, G, T
print("Importance shape:", res.importance.shape)      # (L,) = -mean(non-ref deltas)
print(res.motif_hits)

# Render 3-panel publication figure (PDF, PNG, or SVG)
plot_ism(res, "my_promoter_ism.pdf", top_k_motifs=8)

# Batch process an entire FASTA into per-sequence directories
results = run_mutagenesis_fasta(ens, "examples/sample_promoters.fa", output_dir="ism_out/")
```

---

## Custom Training & Held-Out Evaluation

```python
from helixa import (
    HelixaArchConfig,
    HelixaEnsemble,
    TrainConfig,
    evaluate_test_fold,
    load_dataset,
    train_kfold,
    train_single_fold,
)

# Load any supported format: TSV, CSV, BED+FASTA, CSR dir, or PARM HDF5
bundle = load_dataset(["hepg2_train.tsv"], seq_col="sequence", target_col="activity", feat_col="gene")

# Train a 5-fold group-aware CV ensemble
tcfg = TrainConfig(epochs=12, batch_size=512, cell_type="HepG2")
summary = train_kfold(bundle, output_dir="models/helixa-hepg2", n_folds=5, train_cfg=tcfg)

# Reload immediately via from_pretrained and evaluate on a held-out test set
ens = HelixaEnsemble.from_pretrained("models/helixa-hepg2")
test_bundle = load_dataset(["hepg2_test.tsv"], seq_col="sequence", target_col="activity", feat_col="gene")
metrics = evaluate_test_fold(ens, test_bundle, output_dir="eval_hepg2/")
print(metrics["fragment_all"])
```
