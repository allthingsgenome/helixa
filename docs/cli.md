# CLI Reference

Helixa provides a single unified command-line interface (`helixa`) covering zero-shot inference, variant scoring, *in-silico* mutagenesis, plotting, custom training, held-out evaluation, and `safetensors` export.

```bash
helixa --help
helixa --version
```

---

## PARM to Helixa Migration Cheat-Sheet

| Task | PARM CLI | Helixa CLI |
| --- | --- | --- |
| Predict promoter activity from FASTA | `parm predict -m K562 -i seqs.fa -o out.tsv` | `helixa predict -i seqs.fa -o out.tsv -m k562` |
| Evaluate on held-out test fold | `parm predict --predict_test_fold ...` | `helixa predict --predict-test-fold -i test.tsv -o eval_dir/` (or `helixa evaluate`) |
| Score SNVs & indels | *(manual FASTA construction)* | `helixa score-variants -i vars.vcf -r hg38.fa -o scored.tsv` |
| Single-nucleotide ISM + motifs | `parm mutagenesis ...` *(requires MOODS)* | `helixa mutagenesis -i seqs.fa -o ism_out/ -m k562 --plot` *(zero external binaries)* |
| Plot ISM profile | `parm plot ...` | `helixa plot -i ism_out/<seq_id> -o figure.pdf` |
| Check GPU / CUDA setup | `parm train --check_cuda` | `helixa train --check-cuda` |
| Train a new cell-type model | `parm train ...` *(HDF5 only)* | `helixa train -t data.tsv -o out/ --cell-type HepG2` *(TSV/CSV/BED+FASTA/CSR/HDF5)* |

---

## Commands

### `helixa models`

List built-in Hugging Face shorthand aliases or inspect a model bundle's `config.json`.

```bash
helixa models
helixa models --inspect k562
helixa models --inspect /path/to/local_bundle
```

---

### `helixa predict`

Predict quantitative promoter activity (`Log2RPM`) for sequences in a FASTA/FASTA.gz file, or evaluate a held-out test fold with `--predict-test-fold`.

```bash
# Zero-shot FASTA prediction (5-fold K562 ensemble)
helixa predict \
  --input examples/sample_promoters.fa \
  --output predictions.tsv \
  --model k562 \
  --include-std

# Use only folds 0 and 1 on CPU
helixa predict -i seqs.fa -o preds.tsv -m k562 --folds 0,1 --device cpu

# PARM-compatible test-fold evaluation mode
helixa predict \
  --input test_fold.tsv \
  --output eval_out/ \
  --model k562 \
  --predict-test-fold
```

**Output TSV columns:** `sequence`, `header`, `prediction_<CELL_TYPE>` (plus `prediction_std`, `fold_0..N` when `--include-std` is passed).

---

### `helixa score-variants`

Zero-shot promoter variant effect scoring (`delta_activity = alt_activity - ref_activity`, plus cross-fold uncertainty `delta_std`).

Supports three input schemas automatically:
1. **TSV/CSV with `ref_seq` & `alt_seq`** (optional `id`)
2. **TSV/CSV with `sequence`, `pos`, `ref`, `alt`** (0-based by default; pass `--one-based` for 1-based coordinates; supports SNVs and indels)
3. **VCF / VCF.gz paired with `--reference-fasta`** (extracts a centered `--window-size` window around each allele, splitting multi-allelic ALT entries automatically)

```bash
# Score TSV variants
helixa score-variants -i variants.tsv -o scored.tsv -m k562

# Score VCF variants against hg38
helixa score-variants \
  --input promoter_variants.vcf.gz \
  --reference-fasta hg38.fa.gz \
  --window-size 232 \
  --output scored_vcf.tsv \
  --model k562
```

---

### `helixa mutagenesis`

Compute exhaustive single-nucleotide *in-silico* mutagenesis (`3L + 1` sequences in a single batched pass) and annotate TF binding sites using Helixa's pure-NumPy vectorized PWM scanner.

```bash
# Uses bundled core human promoter TF motif panel (16 canonical TFs)
helixa mutagenesis \
  --input examples/sample_promoters.fa \
  --output ism_out/ \
  --model k562 \
  --plot \
  --plot-format png

# Use a custom MEME or JASPAR motif database (e.g. full JASPAR CORE)
helixa fetch-motifs --output JASPAR2024_CORE_vertebrates.meme
helixa mutagenesis \
  --input promoters.fa \
  --output ism_jaspar/ \
  --motif-db JASPAR2024_CORE_vertebrates.meme
```

**Output layout per sequence (`ism_out/<safe_id>/`):**
- `mutagenesis_<safe_id>.tsv.gz`: `pos`, `ref`, `A`, `C`, `G`, `T` (`pred_mut - pred_wt`), `importance` (`-mean non-ref delta`)
- `hits_<safe_id>.tsv.gz`: motif hits (`motif`, `alt_name`, `start`, `end`, `strand`, `matched_seq`, `pwm_score`, `pwm_rel_score`, `ism_effect`, `role`)
- `metadata.json`: preserves exact original FASTA header verbatim alongside `safe_id`, `seq_len`, and `ref_activity`

Special characters in FASTA headers (such as `CXCR4_chr2:136875708:136875939:-` or `prom/1 | test`) are sanitized into collision-safe directory names while keeping the verbatim header inside `metadata.json` and plot titles.

---

### `helixa plot`

Render a 3-panel publication ISM figure from any per-sequence directory produced by `helixa mutagenesis`.

```bash
helixa plot --input ism_out/SYNTH_TATA_SP1_YY1 --output synth_ism.pdf --top-motifs 8
helixa plot --input ism_out/SYNTH_TATA_SP1_YY1 --output synth_ism.png --dpi 300
```

---

### `helixa train`

Train a single fold (with explicit `--val`) or a K-fold cross-validation ensemble (when `--val` is omitted) on any supported format: `tsv`, `csv`, `bed` (+ `--reference-fasta`), `csr`, or `hdf5`.

```bash
# Inspect PyTorch / CUDA / AMP precision before launching
helixa train --check-cuda

# Train a 5-fold ensemble from a TSV/CSV table
helixa train \
  --train hepg2_promoters.tsv.gz \
  --output models/helixa-hepg2 \
  --cell-type HepG2 \
  --folds 5 \
  --epochs 12

# Train a single fold on GSE301246 BED + hg19 FASTA for MCF7
helixa train \
  --train fold1.bed.gz --train fold2.bed.gz --train fold3.bed.gz --train fold4.bed.gz \
  --val fold0.bed.gz \
  --reference-fasta hg19.fa.gz \
  --target-col Log2RPM_MCF7 \
  --cell-type MCF7 \
  --fold 0 \
  --output models/helixa-mcf7
```

---

### `helixa evaluate`

Evaluate any local or Hugging Face Helixa ensemble on a held-out test split, saving `eval_metrics.json`, `predictions.tsv.gz`, `fragment_scatter.png`, and (when feature IDs are present) `feature_scatter.png`.

```bash
helixa evaluate \
  --input GSE301246_v2_MH4_test.bed.gz \
  --reference-fasta hg19.fa.gz \
  --target-col Log2RPM_K562 \
  --model k562 \
  --output eval_k562/
```

---

### `helixa export`

Convert trained `.pt` fold checkpoints into a checksummed Hugging Face `safetensors` bundle (`fold0..N.safetensors`, `config.json`, `checksums.sha256`, `README.md`).

```bash
helixa export \
  --checkpoints fold0.pt --checkpoints fold1.pt --checkpoints fold2.pt \
  --checkpoints fold3.pt --checkpoints fold4.pt \
  --cell-type K562 \
  --output hf_release/helixa-k562
```

---

### `helixa fetch-motifs`

Download the JASPAR 2024 CORE vertebrates non-redundant MEME database for expanded motif scanning.

```bash
helixa fetch-motifs --output JASPAR2024_CORE_vertebrates.meme
```
