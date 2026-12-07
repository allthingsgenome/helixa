# Exporting & Publishing Releases

This guide documents the exact reproducible workflow used to package Helixa weights as `safetensors` bundles and publish releases to GitHub (`allthingsgenome/helixa`) and Hugging Face Hub (`allthingsgenome/helixa-<celltype>`).

---

## 1. Export Trained Checkpoints to a Hugging Face Bundle

```bash
pixi run helixa export \
  --checkpoints /path/to/run0034_frag_fold0.pt \
  --checkpoints /path/to/run0034_frag_fold1.pt \
  --checkpoints /path/to/run0034_frag_fold2.pt \
  --checkpoints /path/to/run0034_frag_fold3.pt \
  --checkpoints /path/to/run0034_frag_fold4.pt \
  --cell-type K562 \
  --model-card docs/hf_model_card_k562.md \
  --output hf_release/helixa-k562
```

Verify checksums and reload locally before uploading:

```bash
(cd hf_release/helixa-k562 && sha256sum -c checksums.sha256)
pixi run helixa models --inspect hf_release/helixa-k562
```

---

## 2. Publish Source Package to GitHub

Ensure all checks pass (`pixi run check`) and `hf_release/` remains gitignored so binary weights stay exclusively on Hugging Face Hub:

```bash
gh repo create allthingsgenome/helixa \
  --public \
  --description "Lightweight fragment-native deep learning model for human promoter activity prediction, in-silico mutagenesis, and regulatory grammar" \
  --source=. \
  --remote=origin \
  --push
```

Tagging a release:

```bash
git tag -a v0.1.0 -m "Release helixa v0.1.0"
git push origin v0.1.0
```

---

## 3. Publish Model Weights to Hugging Face Hub

Create the per-cell-type model repository and upload the staged bundle:

```bash
hf repos create allthingsgenome/helixa-k562 --type model --public
hf upload allthingsgenome/helixa-k562 hf_release/helixa-k562 . \
  --commit-message "Release helixa-k562 v0.1.0 (5-fold safetensors ensemble)"
```

Verify live end-to-end Hub loading:

```bash
pixi run python -c '
from helixa import HelixaEnsemble
m = HelixaEnsemble.from_pretrained("k562")
print(m.cell_type, m.fold_ids, m.predict(["TATAAAGGGCCGGGCGGGGCCGCGC"]))
'
```
