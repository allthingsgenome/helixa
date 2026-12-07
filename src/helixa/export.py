"""Export trained PyTorch (.pt) checkpoints into Hugging Face safetensors release bundles."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import save

from helixa._constants import ADAPTOR_3P, ADAPTOR_5P
from helixa.config import FoldMetadata, HelixaArchConfig, HelixaEnsembleConfig
from helixa.model import HelixaNet, count_parameters


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def render_default_model_card(cfg: HelixaEnsembleConfig) -> str:
    """Generate a clean Hugging Face Model Card with YAML frontmatter for an exported bundle."""
    ct_lower = cfg.cell_type.lower()
    fold_rows = "\n".join(
        f"| Fold {f.fold} | `{f.filename}` | {f.best_epoch or '-'} | "
        f"{f.val_metrics.get('pearson_r', float('nan')):.5f} | "
        f"`{f.cal_a:.5f}` / `{f.cal_b:.5f}` |"
        for f in cfg.folds
    )
    return f"""---
license: mit
library_name: helixa
tags:
  - biology
  - genomics
  - promoter-activity
  - mpra
  - {ct_lower}
  - dna
  - pytorch
  - safetensors
---

# Helixa ({cfg.cell_type})

A lightweight, fragment-native deep learning ensemble (**{cfg.n_params:,} parameters/fold**, \
{len(cfg.folds)} folds) for quantitative human promoter activity prediction, zero-shot variant \
effect scoring, and nucleotide-resolution *in-silico* mutagenesis in **{cfg.cell_type}** cells.

## Quick Start

```python
from helixa import HelixaEnsemble

model = HelixaEnsemble.from_pretrained("allthingsgenome/helixa-{ct_lower}")
preds = model.predict(["TATAAAGGGCCGGGCGGGGCCGCGCGCGC"])
```

## Exported Folds

| Fold | Weights | Best Epoch | Val Pearson r | Calibration (a / b) |
| --- | --- | ---: | ---: | --- |
{fold_rows}

## License

MIT License.
"""


def export_checkpoints_to_hf_bundle(
    ckpt_paths: Sequence[Path | str],
    output_dir: Path | str,
    cell_type: str = "K562",
    adaptor_5p: str = ADAPTOR_5P,
    adaptor_3p: str = ADAPTOR_3P,
    model_card_text: str | None = None,
) -> Path:
    """Convert one or more ``.pt`` fold checkpoints into a Hugging Face ``safetensors`` bundle.

    Writes ``fold{k}.safetensors``, ``config.json``, ``checksums.sha256``, and ``README.md``.
    """
    if not ckpt_paths:
        raise ValueError("ckpt_paths must contain at least one .pt checkpoint path.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arch_cfg: HelixaArchConfig | None = None
    n_params: int | None = None
    net: HelixaNet | None = None
    folds_meta: list[FoldMetadata] = []
    checksum_lines: list[str] = []

    for idx, raw_p in enumerate(ckpt_paths):
        p = Path(raw_p)
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        this_arch = HelixaArchConfig(**ckpt.get("arch_cfg", {}))
        if arch_cfg is None:
            arch_cfg = this_arch
            net = HelixaNet(arch_cfg)
            n_params = count_parameters(net)
        elif this_arch != arch_cfg:
            raise ValueError(
                f"Architecture mismatch across checkpoints: {p} differs from {ckpt_paths[0]}"
            )

        # Validate state_dict cleanly loads into HelixaNet with strict=True
        assert net is not None and n_params is not None
        net.load_state_dict(ckpt["state_dict"], strict=True)

        fold_id = int(ckpt.get("fold", idx))
        fname = f"fold{fold_id}.safetensors"
        fpath = out_dir / fname

        y_mean = float(ckpt.get("y_mean", 0.0))
        y_std = float(ckpt.get("y_std", 1.0))
        cal_a = float(ckpt.get("cal_a", 1.0))
        cal_b = float(ckpt.get("cal_b", 0.0))

        tensors = {k: v.detach().contiguous() for k, v in net.state_dict().items()}
        st_meta = {
            "model_type": "helixa",
            "cell_type": cell_type,
            "fold": str(fold_id),
            "y_mean": repr(y_mean),
            "y_std": repr(y_std),
            "cal_a": repr(cal_a),
            "cal_b": repr(cal_b),
            "n_params": str(n_params),
        }
        raw_bytes = save(tensors, metadata=st_meta)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        fpath.write_bytes(raw_bytes)
        checksum_lines.append(f"{digest}  {fname}")

        raw_val = ckpt.get("val_metrics", {})
        val_metrics = (
            {str(k): float(v) for k, v in raw_val.items()} if isinstance(raw_val, dict) else {}
        )
        best_ep_raw = ckpt.get("best_epoch")
        best_epoch = int(best_ep_raw) if best_ep_raw is not None else None

        folds_meta.append(
            FoldMetadata(
                fold=fold_id,
                filename=fname,
                sha256=digest,
                y_mean=y_mean,
                y_std=y_std,
                cal_a=cal_a,
                cal_b=cal_b,
                best_epoch=best_epoch,
                val_metrics=val_metrics,
            )
        )

    assert arch_cfg is not None and n_params is not None
    folds_meta.sort(key=lambda f: f.fold)
    checksum_lines.sort(key=lambda line: line.split()[-1])

    ens_cfg = HelixaEnsembleConfig(
        cell_type=cell_type,
        adaptor_5p=adaptor_5p,
        adaptor_3p=adaptor_3p,
        n_params=n_params,
        arch=arch_cfg,
        folds=folds_meta,
    )
    (out_dir / "config.json").write_text(ens_cfg.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (out_dir / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    card = model_card_text if model_card_text is not None else render_default_model_card(ens_cfg)
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    return out_dir
