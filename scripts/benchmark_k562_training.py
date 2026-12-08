#!/usr/bin/env python3
"""Full K562 5-fold training & PARM head-to-head benchmark runner for Helixa.

Trains Helixa K562 fold(s) using the exact GSE301246 ``v2_MH4`` recipe (517,143 params/fold,
12 epochs, hybrid SmoothL1 + Pearson loss, AdamW cosine schedule, EMA + BN resync, affine
calibration), saves a resumable Hugging Face ``safetensors`` bundle, evaluates on the held-out
test fold (plus optional ISM, Motif Insertion, and Synthetic Promoter validation suites), and
verifies that the newly trained model:

1. **Beats published PARM** (Pretrained PARM 5-fold ensemble & Fold 0, plus Clean-Room PARM Fold 0)
   on fragment, feature, and sense-promoter metrics.
2. **Matches published Helixa K562** (``docs/benchmarks.md`` & ``hf_release/helixa-k562``) within
   strict statistical tolerance, including optional live clustered paired bootstrap testing.

Supported K562 fold inputs:
  - Pre-encoded CSR ``.npy`` directory (``--csr-dir``)
  - GSE301246 BED/BED.gz directory + hg19 FASTA (``--bed-dir`` + ``--reference-fasta``)
  - Explicit BED/TSV files (``--fold-beds`` / ``--fold-tsvs`` / ``--train-tsv``)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Published reference baselines (verbatim from docs/benchmarks.md & config.json)
# ---------------------------------------------------------------------------

PUBLISHED_HELIXA_K562_VAL_FOLDS: dict[int, dict[str, float]] = {
    0: {
        "pearson_r": 0.85994,
        "spearman_r": 0.74273,
        "rmse": 0.96546,
        "r2": 0.73950,
        "best_epoch": 12.0,
    },
    1: {
        "pearson_r": 0.85845,
        "spearman_r": 0.74966,
        "rmse": 0.98861,
        "r2": 0.73694,
        "best_epoch": 11.0,
    },
    2: {
        "pearson_r": 0.85485,
        "spearman_r": 0.74304,
        "rmse": 0.98537,
        "r2": 0.73077,
        "best_epoch": 11.0,
    },
    3: {
        "pearson_r": 0.86340,
        "spearman_r": 0.75678,
        "rmse": 0.97196,
        "r2": 0.74546,
        "best_epoch": 12.0,
    },
    4: {
        "pearson_r": 0.85780,
        "spearman_r": 0.74803,
        "rmse": 0.98552,
        "r2": 0.73582,
        "best_epoch": 12.0,
    },
}

PUBLISHED_TEST_BENCHMARKS: dict[str, dict[str, float]] = {
    "helixa_k562_5fold": {
        "n_params": 517_143.0,
        "frag_r": 0.87225,
        "frag_rho": 0.76434,
        "frag_rmse": 0.94322,
        "frag_r2": 0.76030,
        "feat_r": 0.91477,
        "prom_sense_r": 0.94588,
        "sense_r": 0.87605,
        "sense_rmse": 0.97285,
        "anti_r": 0.86700,
        "anti_rmse": 0.91225,
    },
    "pretrained_parm_5fold": {
        "n_params": 742_251.0,
        "frag_r": 0.83557,
        "frag_rho": 0.72794,
        "frag_rmse": 1.05861,
        "frag_r2": 0.69806,
        "feat_r": 0.88679,
        "prom_sense_r": 0.91875,
        "sense_r": 0.84051,
        "sense_rmse": 1.09362,
        "anti_r": 0.82953,
        "anti_rmse": 1.02197,
    },
    "helixa_k562_fold0": {
        "n_params": 517_143.0,
        "frag_r": 0.85910,
        "frag_rho": 0.75104,
        "frag_rmse": 0.98617,
        "frag_r2": 0.73797,
        "feat_r": 0.90738,
        "prom_sense_r": 0.93900,
    },
    "cleanroom_parm_fold0": {
        "n_params": 742_251.0,
        "frag_r": 0.85627,
        "frag_rho": 0.74811,
        "frag_rmse": 0.99594,
        "frag_r2": 0.73275,
        "feat_r": 0.90518,
        "prom_sense_r": 0.93618,
    },
    "pretrained_parm_fold0": {
        "n_params": 742_251.0,
        "frag_r": 0.82308,
        "frag_rho": 0.71435,
        "frag_rmse": 1.09496,
        "frag_r2": 0.67697,
        "feat_r": 0.87970,
        "prom_sense_r": 0.90910,
    },
}

PUBLISHED_EXTRA_BENCHMARKS: dict[str, dict[str, float]] = {
    "ism": {
        "helixa_5fold_mean_r": 0.41760,
        "helixa_5fold_median_r": 0.41665,
        "helixa_5fold_mean_rho": 0.26774,
        "pretrained_parm_5fold_mean_r": 0.39852,
        "pretrained_parm_5fold_median_r": 0.50413,
        "pretrained_parm_5fold_mean_rho": 0.27628,
    },
    "motif_insertion": {
        "helixa_5fold_overall_r": 0.42143,
        "helixa_5fold_overall_rho": 0.43414,
        "helixa_5fold_pos_mean_r": 0.34167,
        "pretrained_parm_5fold_overall_r": 0.16598,
        "pretrained_parm_5fold_overall_rho": 0.22711,
        "pretrained_parm_5fold_pos_mean_r": 0.24313,
    },
    "synthetic_promoters": {
        "helixa_5fold_all_rho": 0.77267,
        "helixa_5fold_short_rho": 0.82644,
        "helixa_5fold_short_r": 0.73942,
        "helixa_5fold_long_rho": 0.87061,
        "pretrained_parm_5fold_all_rho": 0.73870,
        "pretrained_parm_5fold_short_rho": 0.77142,
        "pretrained_parm_5fold_short_r": 0.73762,
        "pretrained_parm_5fold_long_rho": 0.84072,
    },
}


# ---------------------------------------------------------------------------
# Helpers: path resolution, git metadata, CSR caching, metric aggregation
# ---------------------------------------------------------------------------


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_ref_helixa_dir(repo_root: Path) -> Path | None:
    candidates = [repo_root / "hf_release" / "helixa-k562"]
    if repo_root.parent.name == ".worktrees":
        candidates.append(repo_root.parents[1] / "hf_release" / "helixa-k562")
    for cand in candidates:
        if (cand / "config.json").exists():
            return cand
    return None


def _git_info(repo_root: Path) -> dict[str, str]:
    info: dict[str, str] = {"repo_root": str(repo_root), "branch": "unknown", "commit": "unknown"}
    for key, cmd in (
        ("branch", ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"]),
        ("commit", ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"]),
    ):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and res.stdout.strip():
                info[key] = res.stdout.strip()
        except OSError:
            pass
    return info


def _configure_helixa_import(helixa_src: Path | None) -> Path:
    """Ensure the requested ``helixa`` source tree is imported first."""
    src_dir = (
        helixa_src.resolve() if helixa_src is not None else (_default_repo_root() / "src").resolve()
    )
    if not (src_dir / "helixa").is_dir():
        raise FileNotFoundError(f"Expected helixa package directory inside {src_dir}")
    src_str = str(src_dir)
    if src_str in sys.path:
        sys.path.remove(src_str)
    sys.path.insert(0, src_str)
    return src_dir


def _discover_bed_file(bed_dir: Path, split_name: str) -> Path | None:
    candidates = [
        f"GSE301246_v2_MH4_{split_name}.bed.gz",
        f"GSE301246_v2_MH4_{split_name}.bed",
        f"GSE301246_PARM_Training_Library_v2_MH4_normalized_{split_name}.bed.gz",
        f"GSE301246_PARM_Training_Library_v2_MH4_normalized_{split_name}.bed",
        f"{split_name}.bed.gz",
        f"{split_name}.bed",
    ]
    for name in candidates:
        cand = bed_dir / name
        if cand.exists():
            return cand
    return None


def _csr_split_exists(csr_dir: Path, split_name: str) -> bool:
    return (
        (csr_dir / f"{split_name}_seq.npy").exists()
        and (csr_dir / f"{split_name}_offsets.npy").exists()
        and (csr_dir / f"{split_name}_targets.npy").exists()
    )


def _save_csr_split(csr_dir: Path, split_name: str, bundle: Any) -> None:
    csr_dir.mkdir(parents=True, exist_ok=True)
    np.save(csr_dir / f"{split_name}_seq.npy", bundle.seq_concat)
    np.save(csr_dir / f"{split_name}_offsets.npy", bundle.offsets)
    np.save(csr_dir / f"{split_name}_targets.npy", bundle.targets)
    if bundle.feat_ids is not None:
        np.save(csr_dir / f"{split_name}_feat_ids.npy", bundle.feat_ids)
    if bundle.sense is not None:
        np.save(csr_dir / f"{split_name}_sense.npy", bundle.sense)
    if bundle.feat_type is not None:
        np.save(csr_dir / f"{split_name}_feattype.npy", bundle.feat_type)
    if bundle.feat_names is not None:
        (csr_dir / f"{split_name}_feat_names.json").write_text(
            json.dumps(bundle.feat_names), encoding="utf-8"
        )


def _load_or_cache_split(
    split_name: str,
    loader_fn: Any,
    cache_csr_dir: Path | None,
) -> Any:
    from helixa.data import load_csr_dir

    if cache_csr_dir is not None and _csr_split_exists(cache_csr_dir, split_name):
        print(f"  [cache] Loading pre-encoded CSR split '{split_name}' from {cache_csr_dir}")
        return load_csr_dir(cache_csr_dir, [split_name])
    bundle = loader_fn()
    if cache_csr_dir is not None:
        _save_csr_split(cache_csr_dir, split_name, bundle)
        print(
            f"  [cache] Saved CSR split '{split_name}' "
            f"({len(bundle):,} frags) -> {cache_csr_dir}"
        )
    return bundle


def _load_k562_datasets(
    args: argparse.Namespace,
    n_total_folds: int,
    seq_len: int,
) -> tuple[Any, np.ndarray, Any | None]:
    """Load all CV folds (combined bundle + fold_assignments) and optional held-out test bundle."""
    from helixa.data import (
        concatenate_bundles,
        load_bed_fasta_dataset,
        load_csr_dir,
        load_tsv_dataset,
    )
    from helixa.train import _assign_kfold_indices

    cache_dir = Path(args.cache_csr_dir).resolve() if args.cache_csr_dir else None
    fold_bundles: list[Any] = []
    test_bundle: Any | None = None

    if args.csr_dir is not None:
        csr_dir = Path(args.csr_dir).resolve()
        for k in range(n_total_folds):
            sname = f"{args.fold_prefix}{k}"
            if not _csr_split_exists(csr_dir, sname):
                raise FileNotFoundError(
                    f"Missing CSR split '{sname}' in {csr_dir} "
                    f"(expected {sname}_{{seq,offsets,targets}}.npy)."
                )
            b = load_csr_dir(csr_dir, [sname])
            print(f"  Loaded CSR {sname}: {len(b):,} fragments")
            fold_bundles.append(b)
        if args.test_split and _csr_split_exists(csr_dir, args.test_split):
            test_bundle = load_csr_dir(csr_dir, [args.test_split])
            print(f"  Loaded CSR {args.test_split}: {len(test_bundle):,} fragments")

    elif args.bed_dir is not None or args.fold_beds is not None:
        if args.reference_fasta is None:
            raise ValueError("--reference-fasta is required when loading BED inputs.")
        ref_fasta = Path(args.reference_fasta).resolve()
        if not ref_fasta.exists():
            raise FileNotFoundError(f"Reference FASTA not found: {ref_fasta}")

        if args.fold_beds is not None:
            bed_paths = [Path(p).resolve() for p in args.fold_beds]
            if len(bed_paths) != n_total_folds:
                raise ValueError(
                    f"--fold-beds received {len(bed_paths)} files, expected {n_total_folds}."
                )
        else:
            bed_dir = Path(args.bed_dir).resolve()
            bed_paths = []
            for k in range(n_total_folds):
                found = _discover_bed_file(bed_dir, f"{args.fold_prefix}{k}")
                if found is None:
                    raise FileNotFoundError(
                        f"Could not locate fold {k} BED file in {bed_dir} "
                        f"(tried GSE301246_v2_MH4_{args.fold_prefix}{k}.bed[.gz] and "
                        f"{args.fold_prefix}{k}.bed[.gz])."
                    )
                bed_paths.append(found)

        for k, bp in enumerate(bed_paths):
            sname = f"{args.fold_prefix}{k}"
            b = _load_or_cache_split(
                sname,
                lambda p=bp: load_bed_fasta_dataset(
                    p,
                    ref_fasta,
                    target_col=args.target_col,
                    seq_len=seq_len,
                    max_rows=args.max_rows,
                ),
                cache_dir,
            )
            print(f"  Loaded BED {sname} ({bp.name}): {len(b):,} fragments")
            fold_bundles.append(b)

        test_bed: Path | None = None
        if args.test_bed is not None:
            test_bed = Path(args.test_bed).resolve()
        elif args.bed_dir is not None and args.test_split:
            test_bed = _discover_bed_file(Path(args.bed_dir).resolve(), args.test_split)
        if test_bed is not None:
            test_bundle = _load_or_cache_split(
                args.test_split or "test",
                lambda p=test_bed: load_bed_fasta_dataset(
                    p,
                    ref_fasta,
                    target_col=args.target_col,
                    seq_len=seq_len,
                    max_rows=args.max_rows,
                ),
                cache_dir,
            )
            print(f"  Loaded BED test ({test_bed.name}): {len(test_bundle):,} fragments")

    elif args.fold_tsvs is not None:
        tsv_paths = [Path(p).resolve() for p in args.fold_tsvs]
        if len(tsv_paths) != n_total_folds:
            raise ValueError(
                f"--fold-tsvs received {len(tsv_paths)} files, expected {n_total_folds}."
            )
        for k, tp in enumerate(tsv_paths):
            sname = f"{args.fold_prefix}{k}"
            b = _load_or_cache_split(
                sname,
                lambda p=tp: load_tsv_dataset(
                    p,
                    seq_col=args.seq_col,
                    target_col=args.target_col,
                    feat_col=args.feat_col,
                    sense_col=args.sense_col,
                    feat_type_col=args.feat_type_col,
                    seq_len=seq_len,
                    max_rows=args.max_rows,
                ),
                cache_dir,
            )
            print(f"  Loaded TSV {sname} ({tp.name}): {len(b):,} fragments")
            fold_bundles.append(b)

    elif args.train_tsv is not None:
        tp = Path(args.train_tsv).resolve()
        combined = load_tsv_dataset(
            tp,
            seq_col=args.seq_col,
            target_col=args.target_col,
            feat_col=args.feat_col,
            sense_col=args.sense_col,
            feat_type_col=args.feat_type_col,
            seq_len=seq_len,
            max_rows=args.max_rows,
        )
        fold_assignments = _assign_kfold_indices(combined, n_folds=n_total_folds, seed=args.seed)
        print(
            f"  Loaded single TSV ({tp.name}): {len(combined):,} fragments "
            f"(group-split into {n_total_folds} folds)"
        )
        if args.test_tsv is not None:
            test_p = Path(args.test_tsv).resolve()
            test_bundle = load_tsv_dataset(
                test_p,
                seq_col=args.seq_col,
                target_col=args.target_col,
                feat_col=args.feat_col,
                sense_col=args.sense_col,
                feat_type_col=args.feat_type_col,
                seq_len=seq_len,
                max_rows=args.max_rows,
            )
            print(f"  Loaded test TSV ({test_p.name}): {len(test_bundle):,} fragments")
        return combined, fold_assignments, test_bundle

    else:
        raise ValueError(
            "Provide one dataset input: --csr-dir, --bed-dir (+ --reference-fasta), "
            "--fold-beds (+ --reference-fasta), --fold-tsvs, or --train-tsv."
        )

    if test_bundle is None and args.test_tsv is not None:
        test_p = Path(args.test_tsv).resolve()
        test_bundle = load_tsv_dataset(
            test_p,
            seq_col=args.seq_col,
            target_col=args.target_col,
            feat_col=args.feat_col,
            sense_col=args.sense_col,
            feat_type_col=args.feat_type_col,
            seq_len=seq_len,
            max_rows=args.max_rows,
        )
        print(f"  Loaded test TSV ({test_p.name}): {len(test_bundle):,} fragments")

    if test_bundle is None and args.test_bed is not None:
        if args.reference_fasta is None:
            raise ValueError("--reference-fasta is required with --test-bed.")
        test_bed = Path(args.test_bed).resolve()
        test_bundle = _load_or_cache_split(
            args.test_split or "test",
            lambda p=test_bed: load_bed_fasta_dataset(
                p,
                Path(args.reference_fasta).resolve(),
                target_col=args.target_col,
                seq_len=seq_len,
                max_rows=args.max_rows,
            ),
            cache_dir,
        )
        print(f"  Loaded test BED ({test_bed.name}): {len(test_bundle):,} fragments")

    fold_assignments = np.concatenate(
        [np.full(len(b), k, dtype=np.int64) for k, b in enumerate(fold_bundles)]
    )
    combined = concatenate_bundles(fold_bundles)
    return combined, fold_assignments, test_bundle


def _compute_split_metrics(bundle: Any, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute fragment, strand, feature, and sense-promoter metrics matching evaluate_test_fold."""
    from helixa.eval import _aggregate_by_feat_id, compute_regression_metrics

    y_true = bundle.targets.astype(np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    metrics: dict[str, Any] = {"fragment_all": compute_regression_metrics(y_true, yp)}

    if bundle.sense is not None:
        sense_mask = bundle.sense == 1
        anti_mask = bundle.sense == 0
        if np.any(sense_mask):
            metrics["fragment_sense"] = compute_regression_metrics(
                y_true[sense_mask], yp[sense_mask]
            )
        if np.any(anti_mask):
            metrics["fragment_antisense"] = compute_regression_metrics(
                y_true[anti_mask], yp[anti_mask]
            )

    if bundle.feat_ids is not None:
        agg_yt, agg_yp, _ = _aggregate_by_feat_id(bundle.feat_ids, y_true, yp)
        metrics["feature_all"] = compute_regression_metrics(agg_yt, agg_yp)

        if bundle.sense is not None and bundle.feat_type is not None:
            prom_mask = (bundle.sense == 1) & (bundle.feat_type == 0)
            if np.any(prom_mask):
                p_yt, p_yp, p_cnt = _aggregate_by_feat_id(
                    bundle.feat_ids[prom_mask], y_true[prom_mask], yp[prom_mask]
                )
                p5_mask = p_cnt >= 5
                if int(p5_mask.sum()) >= 2:
                    chosen_yt, chosen_yp = p_yt[p5_mask], p_yp[p5_mask]
                    min_frags = 5
                else:
                    chosen_yt, chosen_yp = p_yt, p_yp
                    min_frags = 1
                pm = compute_regression_metrics(chosen_yt, chosen_yp)
                pm["min_frags_per_promoter"] = float(min_frags)
                metrics["promoter_sense"] = pm

    return metrics


def _compute_clustered_bootstrap_pair(
    bundle: Any,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Run fragment-level and feature-level paired clustered bootstrap (pred_a minus pred_b)."""
    from helixa.eval import _aggregate_by_feat_id, paired_cluster_bootstrap_pearson

    y_true = bundle.targets.astype(np.float64)
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    out: dict[str, Any] = {
        "max_abs_pred_diff": float(np.max(np.abs(pa - pb))) if pa.size > 0 else 0.0,
        "mean_abs_pred_diff": float(np.mean(np.abs(pa - pb))) if pa.size > 0 else 0.0,
    }
    if pa.size >= 2 and float(np.std(pa)) > 1e-12 and float(np.std(pb)) > 1e-12:
        out["pred_pearson_r"] = round(float(np.corrcoef(pa, pb)[0, 1]), 6)

    if bundle.feat_ids is not None and len(np.unique(bundle.feat_ids)) >= 2:
        out["fragment_bootstrap"] = paired_cluster_bootstrap_pearson(
            y_true, pa, pb, bundle.feat_ids, n_resamples=n_resamples, seed=seed
        )
        # Aggregate both models by feature ID on the same unique sorted feature grid
        agg_yt_a, agg_pa, _ = _aggregate_by_feat_id(bundle.feat_ids, y_true, pa)
        _, agg_pb, _ = _aggregate_by_feat_id(bundle.feat_ids, y_true, pb)
        feat_cids = np.arange(len(agg_yt_a), dtype=np.int64)
        out["feature_bootstrap"] = paired_cluster_bootstrap_pearson(
            agg_yt_a, agg_pa, agg_pb, feat_cids, n_resamples=n_resamples, seed=seed
        )
    elif pa.size >= 2:
        row_cids = np.arange(pa.size, dtype=np.int64)
        out["fragment_bootstrap"] = paired_cluster_bootstrap_pearson(
            y_true, pa, pb, row_cids, n_resamples=n_resamples, seed=seed
        )
    return out


def _load_external_predictions(
    path: Path, expected_len: int, key: str | None = None
) -> np.ndarray:
    suf = path.suffix.lower()
    if suf == ".npy":
        arr = np.load(path).reshape(-1).astype(np.float64)
    elif suf == ".npz":
        with np.load(path) as zf:
            cands = (
                [key]
                if key
                else ["pretrained_parm_ens", "y_pred", "pred", "parm_pred", "pretrained_parm_f0"]
            )
            chosen = next((k for k in cands if k in zf.files), None)
            if chosen is None:
                raise KeyError(
                    f"Could not find prediction key {cands} in {path}; keys={list(zf.files)}"
                )
            arr = np.asarray(zf[chosen], dtype=np.float64).reshape(-1)
    else:
        df = pd.read_csv(path, sep="\t")
        lower_map = {str(c).lower(): c for c in df.columns}
        cand_list = (
            [key.lower()] if key else ["y_pred", "pred", "parm_pred", "prediction"]
        )
        cand = next((lower_map[k] for k in cand_list if k in lower_map), None)
        if cand is None:
            raise KeyError(
                f"Could not find prediction column in {path}; columns={list(df.columns)}"
            )
        arr = pd.to_numeric(df[cand], errors="coerce").to_numpy(dtype=np.float64)
    if len(arr) != expected_len:
        raise ValueError(
            f"External predictions length ({len(arr)}) != test bundle length ({expected_len})."
        )
    return np.asarray(arr, dtype=np.float64)


def _find_col(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    lower_map = {str(c).lower(): str(c) for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _evaluate_extra_gse_suites(
    ensemble: Any,
    args: argparse.Namespace,
    batch_size: int,
) -> dict[str, Any]:
    """Optionally evaluate Benchmarks 2, 3, and 4 from external GSE301246 validation TSVs."""
    from scipy.stats import pearsonr, spearmanr

    results: dict[str, Any] = {}
    seq_cands = (
        "sequence",
        "seq",
        "query.seq",
        "oligo_sequence",
        "dna_sequence",
        "promoter_sequence",
    )
    y_cands = (
        "expression.normalized.log2rpm.k562.averaged",
        "log2rpm_k562",
        "k562",
        "activity",
        "y",
        "target",
        "log2_activity",
    )

    if args.gse_ism_tsv:
        p = Path(args.gse_ism_tsv).resolve()
        df = pd.read_csv(p, sep="\t", low_memory=False)
        if (
            "full_oligo" in df.columns
            and "seq_type" in df.columns
            and "expression.normalized.log2rpm.K562.averaged" in df.columns
        ):
            # Official GSE301246 Saturated Mutagenesis schema (WT-subtracted mutant deltas)
            df = df.copy()
            df["insert_full"] = df["full_oligo"].astype(str).str.extract(
                r"aggtagcgaaccagtgat([ACGT]+)"
            )
            df["prom_seq_232"] = df["insert_full"].str[:232]
            agg = df.dropna(subset=["prom_seq_232"]).groupby(
                ["promoter", "seq_type", "mutation.position", "ref", "alt", "prom_seq_232"],
                as_index=False,
            ).agg(k562_mean=("expression.normalized.log2rpm.K562.averaged", "mean"))
            preds = ensemble.predict(
                agg["prom_seq_232"].astype(str).tolist(), batch_size=batch_size
            )
            agg["pred"] = preds
            per_prom: dict[str, dict[str, float]] = {}
            rs: list[float] = []
            rhos: list[float] = []
            n_mut_total = 0
            for pname, grp in agg.groupby("promoter"):
                wt_rows = grp[grp["seq_type"] == "WT"]
                mut_rows = grp[grp["seq_type"] == "MUT"]
                if wt_rows.empty or len(mut_rows) < 5:
                    continue
                yd = mut_rows["k562_mean"].to_numpy(dtype=np.float64) - float(
                    wt_rows["k562_mean"].mean()
                )
                pd_arr = mut_rows["pred"].to_numpy(dtype=np.float64) - float(
                    wt_rows["pred"].mean()
                )
                gm = np.isfinite(yd) & np.isfinite(pd_arr)
                if int(gm.sum()) >= 3:
                    pr = float(pearsonr(yd[gm], pd_arr[gm])[0])
                    ps = float(spearmanr(yd[gm], pd_arr[gm]).statistic)
                    if math.isfinite(pr) and math.isfinite(ps):
                        per_prom[str(pname)] = {
                            "n": float(gm.sum()),
                            "pearson_r": round(pr, 5),
                            "spearman_r": round(ps, 5),
                        }
                        rs.append(pr)
                        rhos.append(ps)
                        n_mut_total += int(gm.sum())
            ism_res: dict[str, Any] = {
                "n": n_mut_total,
                "n_promoters": len(rs),
                "mean_pearson_r": round(float(np.mean(rs)), 5) if rs else 0.0,
                "median_pearson_r": round(float(np.median(rs)), 5) if rs else 0.0,
                "mean_spearman_r": round(float(np.mean(rhos)), 5) if rhos else 0.0,
                "per_promoter": per_prom,
            }
            results["ism"] = ism_res
        else:
            seq_col = _find_col(df, seq_cands)
            y_col = _find_col(df, y_cands)
            if seq_col is None or y_col is None:
                raise KeyError(f"ISM TSV {p} missing seq/target col; columns={list(df.columns)}")
            seqs = df[seq_col].astype(str).tolist()
            y_true = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
            preds = ensemble.predict(seqs, batch_size=batch_size)
            mask = np.isfinite(y_true) & np.isfinite(preds)

            ism_res = {
                "n": int(mask.sum()),
                "overall_pearson_r": (
                    round(float(pearsonr(y_true[mask], preds[mask])[0]), 5)
                    if int(mask.sum()) >= 2
                    else 0.0
                ),
                "overall_spearman_r": (
                    round(float(spearmanr(y_true[mask], preds[mask]).statistic), 5)
                    if int(mask.sum()) >= 2
                    else 0.0
                ),
            }
            prom_col = _find_col(
                df, ("promoter", "gene", "gene_name", "locus", "region", "feat", "promoter_name")
            )
            if prom_col is not None:
                per_prom = {}
                rs = []
                rhos = []
                for pname, grp in df.groupby(prom_col):
                    idx = grp.index.to_numpy()
                    gm = np.isfinite(y_true[idx]) & np.isfinite(preds[idx])
                    if int(gm.sum()) >= 3:
                        pr = float(pearsonr(y_true[idx][gm], preds[idx][gm])[0])
                        ps = float(spearmanr(y_true[idx][gm], preds[idx][gm]).statistic)
                        if math.isfinite(pr) and math.isfinite(ps):
                            per_prom[str(pname)] = {
                                "n": float(gm.sum()),
                                "pearson_r": round(pr, 5),
                                "spearman_r": round(ps, 5),
                            }
                            rs.append(pr)
                            rhos.append(ps)
                if rs:
                    ism_res["n_promoters"] = len(rs)
                    ism_res["mean_pearson_r"] = round(float(np.mean(rs)), 5)
                    ism_res["median_pearson_r"] = round(float(np.median(rs)), 5)
                    ism_res["mean_spearman_r"] = round(float(np.mean(rhos)), 5)
                    ism_res["per_promoter"] = per_prom
            results["ism"] = ism_res

    if args.gse_motif_tsv:
        p = Path(args.gse_motif_tsv).resolve()
        df = pd.read_csv(p, sep="\t", low_memory=False)
        if (
            "experiment" in df.columns
            and "inserted_relative_position" in df.columns
            and "expression.normalized.log2rpm.K562.averaged" in df.columns
        ):
            # Official GSE301246 Motif Insertion barcode-aggregated schema
            df = df.dropna(
                subset=["sequence", "expression.normalized.log2rpm.K562.averaged"]
            ).groupby(
                [
                    "experiment",
                    "promoter",
                    "inserted_motif",
                    "inserted_relative_position",
                    "condition",
                    "sequence",
                ],
                dropna=False,
                as_index=False,
            ).agg(Log2RPM_K562=("expression.normalized.log2rpm.K562.averaged", "mean"))
        seq_col = _find_col(df, seq_cands)
        y_col = _find_col(df, y_cands)
        if seq_col is None or y_col is None:
            raise KeyError(f"Motif TSV {p} missing seq/target col; columns={list(df.columns)}")
        seqs = df[seq_col].astype(str).tolist()
        y_true = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
        preds = ensemble.predict(seqs, batch_size=batch_size)
        mask = np.isfinite(y_true) & np.isfinite(preds)
        motif_res: dict[str, Any] = {
            "n": int(mask.sum()),
            "overall_pearson_r": (
                round(float(pearsonr(y_true[mask], preds[mask])[0]), 5)
                if int(mask.sum()) >= 2
                else 0.0
            ),
            "overall_spearman_r": (
                round(float(spearmanr(y_true[mask], preds[mask]).statistic), 5)
                if int(mask.sum()) >= 2
                else 0.0
            ),
        }
        prom_col = _find_col(df, ("promoter", "background", "gene", "locus", "feat"))
        tf_col = _find_col(df, ("inserted_motif", "motif", "tf", "motif_name"))
        if prom_col is not None and tf_col is not None:
            pos_rs: list[float] = []
            pos_rhos: list[float] = []
            sub_df = df.dropna(subset=[tf_col])
            sub_df = sub_df[sub_df[tf_col].astype(str).str.strip().ne("")]
            min_grp = 10 if "inserted_relative_position" in df.columns else 3
            for _, grp in sub_df.groupby([prom_col, tf_col]):
                idx = grp.index.to_numpy()
                gm = np.isfinite(y_true[idx]) & np.isfinite(preds[idx])
                if int(gm.sum()) >= min_grp:
                    pr = float(pearsonr(y_true[idx][gm], preds[idx][gm])[0])
                    ps = float(spearmanr(y_true[idx][gm], preds[idx][gm]).statistic)
                    if math.isfinite(pr) and math.isfinite(ps):
                        pos_rs.append(pr)
                        pos_rhos.append(ps)
            if pos_rs:
                motif_res["n_profiles"] = len(pos_rs)
                motif_res["pos_mean_pearson_r"] = round(float(np.mean(pos_rs)), 5)
                motif_res["pos_median_pearson_r"] = round(float(np.median(pos_rs)), 5)
                motif_res["pos_mean_spearman_r"] = round(float(np.mean(pos_rhos)), 5)
        results["motif_insertion"] = motif_res

    if args.gse_synth_tsv:
        p = Path(args.gse_synth_tsv).resolve()
        df = pd.read_csv(p, sep="\t", low_memory=False)
        if (
            "library" in df.columns
            and "query.seq" in df.columns
            and "expression.normalized.log2rpm.K562.averaged" in df.columns
        ):
            df = df.dropna(
                subset=["query.seq", "expression.normalized.log2rpm.K562.averaged"]
            ).groupby(["library", "query.seq"], as_index=False).agg(
                Log2RPM_K562=("expression.normalized.log2rpm.K562.averaged", "mean")
            )
        seq_col = _find_col(df, seq_cands)
        y_col = _find_col(df, y_cands)
        if seq_col is None or y_col is None:
            raise KeyError(f"Synthetic TSV {p} missing seq/target col; columns={list(df.columns)}")
        seqs = df[seq_col].astype(str).tolist()
        lens = np.array([len(s) for s in seqs], dtype=np.int64)
        y_true = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
        preds = ensemble.predict(seqs, batch_size=batch_size)

        # Rank-based Spearman handles ±inf cleanly (matching docs/benchmarks.md)
        def _safe_rho(m: np.ndarray) -> float | None:
            valid = m & ~np.isnan(y_true) & ~np.isnan(preds)
            if int(valid.sum()) < 2:
                return None
            return round(float(spearmanr(y_true[valid], preds[valid]).statistic), 5)

        def _safe_r(m: np.ndarray) -> float | None:
            valid = m & np.isfinite(y_true) & np.isfinite(preds)
            if int(valid.sum()) < 2:
                return None
            return round(float(pearsonr(y_true[valid], preds[valid])[0]), 5)

        all_m = np.ones(len(seqs), dtype=bool)
        if "library" in df.columns:
            short_m = (df["library"].astype(str) == "synthetic.promoters.short.70bp").to_numpy()
            long_m = (df["library"].astype(str) == "synthetic.promoters.long.232bp").to_numpy()
        else:
            short_m = lens <= 100
            long_m = lens > 100
        results["synthetic_promoters"] = {
            "n_all": int(len(seqs)),
            "n_short": int(short_m.sum()),
            "n_long": int(long_m.sum()),
            "all_spearman_r": _safe_rho(all_m),
            "short_spearman_r": _safe_rho(short_m),
            "short_pearson_r": _safe_r(short_m),
            "long_spearman_r": _safe_rho(long_m),
        }

    return results


# ---------------------------------------------------------------------------
# Acceptance gates & report formatting
# ---------------------------------------------------------------------------


def evaluate_parm_and_helixa_gates(
    report: dict[str, Any],
    max_helixa_drop: float = 0.005,
    cleanroom_parm_margin: float = 0.0,
) -> list[dict[str, Any]]:
    """Evaluate structured pass/fail gates against published PARM & Helixa K562 benchmarks."""
    gates: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, observed: float, threshold: float, cmp_op: str, ref: str):
        gates.append(
            {
                "gate": name,
                "passed": bool(passed),
                "observed": round(float(observed), 5),
                "threshold": round(float(threshold), 5),
                "operator": cmp_op,
                "reference": ref,
            }
        )

    fold_ids: list[int] = [int(k) for k in report.get("trained_folds", [])]
    is_ensemble = len(fold_ids) >= 2

    # 1. Validation-fold parity vs published Helixa K562 per-fold val_r
    val_rs = [
        float(s["val_metrics"]["pearson_r"])
        for s in report.get("fold_summaries", [])
        if "val_metrics" in s and "pearson_r" in s["val_metrics"]
    ]
    pub_val_rs = [
        PUBLISHED_HELIXA_K562_VAL_FOLDS[k]["pearson_r"]
        for k in fold_ids
        if k in PUBLISHED_HELIXA_K562_VAL_FOLDS
    ]
    if val_rs and len(val_rs) == len(pub_val_rs):
        obs_mean_val = float(np.mean(val_rs))
        ref_mean_val = float(np.mean(pub_val_rs))
        thr = ref_mean_val - max_helixa_drop
        _add(
            "val_matches_published_helixa_mean_r",
            obs_mean_val >= thr,
            obs_mean_val,
            thr,
            ">=",
            f"Published Helixa K562 val mean r ({ref_mean_val:.5f}) - {max_helixa_drop:.4f}",
        )

    # 2. Held-out test fold gates vs Pretrained PARM, Clean-Room PARM, and Published Helixa
    test_m = report.get("test_metrics")
    if test_m:
        parm_key = "pretrained_parm_5fold" if is_ensemble else "pretrained_parm_fold0"
        parm_ref = PUBLISHED_TEST_BENCHMARKS[parm_key]
        parm_label = "Pretrained PARM 5-fold ens" if is_ensemble else "Pretrained PARM Fold 0"

        frag = test_m["fragment_all"]
        _add(
            "beats_pretrained_parm_frag_r",
            float(frag["pearson_r"]) > parm_ref["frag_r"],
            float(frag["pearson_r"]),
            parm_ref["frag_r"],
            ">",
            parm_label,
        )
        _add(
            "beats_pretrained_parm_frag_rmse",
            float(frag["rmse"]) < parm_ref["frag_rmse"],
            float(frag["rmse"]),
            parm_ref["frag_rmse"],
            "<",
            parm_label,
        )
        if "feature_all" in test_m:
            _add(
                "beats_pretrained_parm_feat_r",
                float(test_m["feature_all"]["pearson_r"]) > parm_ref["feat_r"],
                float(test_m["feature_all"]["pearson_r"]),
                parm_ref["feat_r"],
                ">",
                parm_label,
            )
        if "promoter_sense" in test_m:
            _add(
                "beats_pretrained_parm_promoter_sense_r",
                float(test_m["promoter_sense"]["pearson_r"]) > parm_ref["prom_sense_r"],
                float(test_m["promoter_sense"]["pearson_r"]),
                parm_ref["prom_sense_r"],
                ">",
                parm_label,
            )

        # Published Helixa test-fold parity gate
        if len(fold_ids) == 5:
            h_ref = PUBLISHED_TEST_BENCHMARKS["helixa_k562_5fold"]
            thr = h_ref["frag_r"] - max_helixa_drop
            _add(
                "matches_published_helixa_5fold_frag_r",
                float(frag["pearson_r"]) >= thr,
                float(frag["pearson_r"]),
                thr,
                ">=",
                f"Published Helixa 5-fold frag r ({h_ref['frag_r']:.5f}) - {max_helixa_drop:.4f}",
            )
        elif fold_ids == [0]:
            h_ref = PUBLISHED_TEST_BENCHMARKS["helixa_k562_fold0"]
            thr = h_ref["frag_r"] - max_helixa_drop
            _add(
                "matches_published_helixa_fold0_frag_r",
                float(frag["pearson_r"]) >= thr,
                float(frag["pearson_r"]),
                thr,
                ">=",
                f"Published Helixa Fold 0 frag r ({h_ref['frag_r']:.5f}) - {max_helixa_drop:.4f}",
            )

        # Clean-Room PARM Fold 0 check whenever Fold 0 was evaluated on test split
        per_fold_test = report.get("per_fold_test_metrics", {})
        f0_m = per_fold_test.get("0") or per_fold_test.get(0)
        if f0_m and "fragment_all" in f0_m:
            cr_ref = PUBLISHED_TEST_BENCHMARKS["cleanroom_parm_fold0"]["frag_r"]
            thr = cr_ref - cleanroom_parm_margin
            _add(
                "fold0_compares_cleanroom_parm_frag_r",
                float(f0_m["fragment_all"]["pearson_r"]) >= thr,
                float(f0_m["fragment_all"]["pearson_r"]),
                thr,
                ">=",
                f"Clean-Room PARM Fold 0 frag r ({cr_ref:.5f}) - {cleanroom_parm_margin:.4f}",
            )

        # Live reference Helixa K562 comparison (same test split, same machine)
        ref_live = report.get("reference_helixa_live_test_metrics")
        if ref_live and "fragment_all" in ref_live:
            ref_r = float(ref_live["fragment_all"]["pearson_r"])
            obs_r = float(frag["pearson_r"])
            if len(fold_ids) == 5:
                _add(
                    "live_parity_vs_published_helixa_weights",
                    obs_r >= ref_r - max_helixa_drop,
                    obs_r,
                    ref_r - max_helixa_drop,
                    ">=",
                    f"Live hf_release/helixa-k562 frag r ({ref_r:.5f}) - {max_helixa_drop:.4f}",
                )

    return gates


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format a concise Markdown summary comparing trained Helixa vs PARM and published Helixa."""
    lines: list[str] = ["# Helixa K562 Full-Training Benchmark Report\n"]
    meta = report["meta"]
    lines.append(f"- **Git branch / commit:** `{meta['branch']}` @ `{meta['commit']}`")
    lines.append(f"- **Helixa source:** `{meta['helixa_file']}`")
    lines.append(f"- **Device / AMP:** `{meta['device']}` (`{meta['amp_dtype']}`)")
    lines.append(f"- **Parameters/fold:** `{meta['n_params']:,}` (vs PARM `742,251`)")
    lines.append(f"- **Trained folds:** `{report['trained_folds']}`")
    lines.append(
        f"- **Timing:** load `{meta['load_sec']:.1f}s` | "
        f"train `{meta['train_total_sec']:.1f}s` | eval `{meta['eval_sec']:.1f}s`"
    )
    if meta.get("peak_cuda_mb") is not None:
        lines.append(f"- **Peak CUDA memory:** `{meta['peak_cuda_mb']:.1f} MB`")

    # 1. Per-fold validation table
    if report.get("fold_summaries"):
        lines.append("\n## 1. Per-Fold Validation Performance vs Published Helixa K562\n")
        lines.append(
            "| Fold | Best Ep | Val *r* | Pub Helixa Val *r* | Δ *r* | Val *ρ* | "
            "Val RMSE | Train Time (s) | Status |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for fs in report["fold_summaries"]:
            k = int(fs["fold"])
            vm = fs["val_metrics"]
            pub = PUBLISHED_HELIXA_K562_VAL_FOLDS.get(k)
            pub_s = f"{pub['pearson_r']:.5f}" if pub else "n/a"
            d_s = f"{vm['pearson_r'] - pub['pearson_r']:+.5f}" if pub else "n/a"
            status = "resumed" if fs.get("resumed") else "trained"
            lines.append(
                f"| {k} | {fs.get('best_epoch', '-')} | **{vm['pearson_r']:.5f}** | {pub_s} | "
                f"{d_s} | {vm['spearman_r']:.5f} | {vm['rmse']:.5f} | "
                f"{fs.get('total_train_sec', 0.0):.1f} | {status} |"
            )

    # 2. Held-out test fold comparison vs PARM & Published Helixa
    test_m = report.get("test_metrics")
    if test_m:
        lines.append("\n## 2. Held-Out Test Fold Comparison vs PARM & Published Helixa K562\n")
        lines.append(
            "| Model | Params/Fold | Frag All *r* | Frag All *ρ* | Frag RMSE | Frag *R²* | "
            "Feature *r* | Promoter Sense+ *r* |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

        def _row(label: str, params: int, m: dict[str, Any], bold: bool = False) -> str:
            f = m["fragment_all"]
            feat_s = f"{m['feature_all']['pearson_r']:.5f}" if "feature_all" in m else "n/a"
            prom_s = f"{m['promoter_sense']['pearson_r']:.5f}" if "promoter_sense" in m else "n/a"
            b = "**" if bold else ""
            return (
                f"| {b}{label}{b} | {params:,} | {b}{f['pearson_r']:.5f}{b} | "
                f"{f['spearman_r']:.5f} | {f['rmse']:.5f} | {f['r2']:.5f} | "
                f"{feat_s} | {prom_s} |"
            )

        def _pub_row(label: str, key: str) -> str:
            p = PUBLISHED_TEST_BENCHMARKS[key]
            return (
                f"| {label} | {int(p['n_params']):,} | {p['frag_r']:.5f} | "
                f"{p['frag_rho']:.5f} | {p['frag_rmse']:.5f} | {p['frag_r2']:.5f} | "
                f"{p['feat_r']:.5f} | {p['prom_sense_r']:.5f} |"
            )

        k_cnt = len(report["trained_folds"])
        lines.append(
            _row(f"Trained Helixa K562 ({k_cnt}-fold)", int(meta["n_params"]), test_m, bold=True)
        )
        if report.get("reference_helixa_live_test_metrics"):
            lines.append(
                _row(
                    "Live Published Helixa K562 (hf_release)",
                    517_143,
                    report["reference_helixa_live_test_metrics"],
                )
            )
        lines.append(_pub_row("Published Helixa K562 (5-fold ens, docs)", "helixa_k562_5fold"))
        lines.append(_pub_row("Pretrained PARM (5-fold ens, docs)", "pretrained_parm_5fold"))

        per_fold = report.get("per_fold_test_metrics", {})
        f0_m = per_fold.get("0") or per_fold.get(0)
        if f0_m:
            lines.append(_row("Trained Helixa K562 (Fold 0)", int(meta["n_params"]), f0_m))
        lines.append(_pub_row("Published Helixa K562 (Fold 0, docs)", "helixa_k562_fold0"))
        lines.append(_pub_row("Clean-Room PARM (Fold 0, docs)", "cleanroom_parm_fold0"))
        lines.append(_pub_row("Pretrained PARM (Fold 0, docs)", "pretrained_parm_fold0"))

        # Strand breakdown if present
        if "fragment_sense" in test_m and "fragment_antisense" in test_m:
            lines.append("\n### Strand Breakdown (Held-Out Test Fold)\n")
            lines.append(
                "| Model | Sense+ Frag *r* | Sense+ RMSE | Antisense− Frag *r* | Antisense− RMSE |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            fs_m, fa_m = test_m["fragment_sense"], test_m["fragment_antisense"]
            lines.append(
                f"| **Trained Helixa K562 ({k_cnt}-fold)** | **{fs_m['pearson_r']:.5f}** | "
                f"{fs_m['rmse']:.5f} | **{fa_m['pearson_r']:.5f}** | {fa_m['rmse']:.5f} |"
            )
            for lbl, key in (
                ("Published Helixa K562 (5-fold ens)", "helixa_k562_5fold"),
                ("Pretrained PARM (5-fold ens)", "pretrained_parm_5fold"),
            ):
                p = PUBLISHED_TEST_BENCHMARKS[key]
                lines.append(
                    f"| {lbl} | {p['sense_r']:.5f} | {p['sense_rmse']:.5f} | "
                    f"{p['anti_r']:.5f} | {p['anti_rmse']:.5f} |"
                )

    # 3. Live clustered paired bootstrap comparisons
    for section_key, title in (
        (
            "bootstrap_vs_reference_helixa",
            "Live Paired Bootstrap: Trained Helixa vs Published Helixa",
        ),
        ("bootstrap_vs_parm", "Live Paired Bootstrap: Trained Helixa vs PARM"),
    ):
        boot = report.get(section_key)
        if boot:
            lines.append(f"\n## {title}\n")
            lines.append(
                f"- Max abs pred diff: `{boot['max_abs_pred_diff']:.5f}` | "
                f"Mean abs pred diff: `{boot['mean_abs_pred_diff']:.5f}`"
                + (
                    f" | Pred Pearson *r*: `{boot['pred_pearson_r']:.6f}`"
                    if "pred_pearson_r" in boot
                    else ""
                )
            )
            lines.append(
                "\n| Level | Clusters | Resamples | Δ Pearson *r* | SE | 95% CI | Two-Sided *p* |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | --- | ---: |")
            for lvl_key, lvl_lbl in (
                ("fragment_bootstrap", "Fragment"),
                ("feature_bootstrap", "Feature"),
            ):
                b = boot.get(lvl_key)
                if b:
                    lines.append(
                        f"| {lvl_lbl} | {b['n_clusters']:,} | {b['n_resamples']:,} | "
                        f"{b['point_delta']:+.5f} | {b['se']:.5f} | "
                        f"`[{b['ci_95_low']:+.5f}, {b['ci_95_high']:+.5f}]` | "
                        f"{b['p_two_sided']:.5f} |"
                    )

    # 4. Optional downstream GSE301246 suites
    extra = report.get("extra_gse_suites")
    if extra:
        lines.append("\n## Downstream GSE301246 Validation Suites\n")
        if "ism" in extra:
            im = extra["ism"]
            ref = PUBLISHED_EXTRA_BENCHMARKS["ism"]
            metric_str = (
                f"mean *r*={im['mean_pearson_r']:.5f}, median *r*={im['median_pearson_r']:.5f}, "
                f"mean *ρ*={im['mean_spearman_r']:.5f} ({im['n_promoters']} promoters)"
                if "mean_pearson_r" in im
                else (
                    f"overall *r*={im['overall_pearson_r']:.5f}, "
                    f"*ρ*={im['overall_spearman_r']:.5f}"
                )
            )
            lines.append(
                f"- **Saturated Mutagenesis ISM** (*n*={im['n']:,}): {metric_str} "
                f"(Published Helixa mean *r*={ref['helixa_5fold_mean_r']:.5f} vs "
                f"PARM={ref['pretrained_parm_5fold_mean_r']:.5f})"
            )
        if "motif_insertion" in extra:
            mm = extra["motif_insertion"]
            ref = PUBLISHED_EXTRA_BENCHMARKS["motif_insertion"]
            pos_s = (
                f", positional mean *r*={mm['pos_mean_pearson_r']:.5f} "
                f"({mm['n_profiles']} profiles)"
                if "pos_mean_pearson_r" in mm
                else ""
            )
            lines.append(
                f"- **Motif Insertion Grammar** (*n*={mm['n']:,}): "
                f"overall *r*={mm['overall_pearson_r']:.5f}, "
                f"*ρ*={mm['overall_spearman_r']:.5f}{pos_s} "
                f"(Published Helixa *r*={ref['helixa_5fold_overall_r']:.5f} vs "
                f"PARM={ref['pretrained_parm_5fold_overall_r']:.5f})"
            )
        if "synthetic_promoters" in extra:
            sm = extra["synthetic_promoters"]
            ref = PUBLISHED_EXTRA_BENCHMARKS["synthetic_promoters"]
            lines.append(
                f"- **Synthetic Promoters** (*n*={sm['n_all']:,}): "
                f"All *ρ*={sm['all_spearman_r']}, Short *ρ*={sm['short_spearman_r']} "
                f"(Short *r*={sm['short_pearson_r']}), Long *ρ*={sm['long_spearman_r']} "
                f"(Published Helixa All *ρ*={ref['helixa_5fold_all_rho']:.5f} vs "
                f"PARM={ref['pretrained_parm_5fold_all_rho']:.5f})"
            )

    # 5. Acceptance gates
    gates = report.get("gates", [])
    if gates:
        lines.append("\n## Acceptance Gates (vs PARM & Published Helixa K562)\n")
        lines.append("| Gate | Observed | Threshold | Reference | Status |")
        lines.append("| --- | ---: | --- | --- | --- |")
        for g in gates:
            st = "PASS" if g["passed"] else "FAIL"
            lines.append(
                f"| `{g['gate']}` | {g['observed']:.5f} | "
                f"`{g['operator']} {g['threshold']:.5f}` | {g['reference']} | **{st}** |"
            )
        verdict = "ALL GATES PASSED" if all(g["passed"] for g in gates) else "GATE FAILURE"
        lines.append(f"\n**Verdict:** {verdict}\n")
    elif report.get("gates_skipped"):
        lines.append("\n> Acceptance gates skipped (`--skip-gates`).\n")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = _default_repo_root()
    default_ref = _default_ref_helixa_dir(repo_root)

    parser = argparse.ArgumentParser(
        description=(
            "Train Helixa K562 fold(s) on GSE301246 v2_MH4 data and benchmark "
            "head-to-head against published PARM and Helixa K562 baselines."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Code & output
    parser.add_argument(
        "--helixa-src",
        type=Path,
        default=repo_root / "src",
        help=(
            "Path to Helixa src/ directory to benchmark "
            "(defaults to this script's repo/worktree)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for trained safetensors bundle, plots, and benchmark reports.",
    )

    # Dataset input layouts
    data_grp = parser.add_argument_group("Dataset inputs (choose one layout)")
    data_grp.add_argument(
        "--csr-dir",
        type=Path,
        default=None,
        help="Pre-encoded CSR directory with fold0..fold4_{seq,offsets,targets}.npy (+ test).",
    )
    data_grp.add_argument(
        "--bed-dir",
        type=Path,
        default=None,
        help="Directory containing GSE301246_v2_MH4_fold{0..4}.bed.gz (+ test.bed.gz).",
    )
    data_grp.add_argument(
        "--fold-beds",
        type=Path,
        nargs="+",
        default=None,
        help="Explicit list of 5 fold BED/BED.gz files (in fold order 0..N-1).",
    )
    data_grp.add_argument(
        "--test-bed",
        type=Path,
        default=None,
        help="Explicit held-out test BED/BED.gz file.",
    )
    data_grp.add_argument(
        "--reference-fasta",
        type=Path,
        default=None,
        help="Reference genome FASTA/FASTA.gz (e.g. hg19.fa.gz) required for BED inputs.",
    )
    data_grp.add_argument(
        "--fold-tsvs",
        type=Path,
        nargs="+",
        default=None,
        help="Explicit list of fold TSV/CSV files (in fold order 0..N-1).",
    )
    data_grp.add_argument(
        "--train-tsv",
        type=Path,
        default=None,
        help="Single TSV/CSV file split into N group-aware folds via --feat-col.",
    )
    data_grp.add_argument(
        "--test-tsv",
        type=Path,
        default=None,
        help="Optional held-out test TSV/CSV file.",
    )
    data_grp.add_argument(
        "--cache-csr-dir",
        type=Path,
        default=None,
        help="Optional directory to save/reuse pre-encoded CSR .npy splits from BED/TSV inputs.",
    )
    data_grp.add_argument("--fold-prefix", type=str, default="fold")
    data_grp.add_argument("--test-split", type=str, default="test")
    data_grp.add_argument("--target-col", type=str, default="Log2RPM_K562")
    data_grp.add_argument("--seq-col", type=str, default="sequence")
    data_grp.add_argument("--feat-col", type=str, default="FEAT")
    data_grp.add_argument("--sense-col", type=str, default="FEATsense")
    data_grp.add_argument("--feat-type-col", type=str, default="FEATtype")
    data_grp.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional per-file row cap for quick dry runs.",
    )

    # Training recipe (defaults match verified K562 run0034_frag 517,143-param recipe)
    train_grp = parser.add_argument_group("Training recipe (defaults = official K562 recipe)")
    train_grp.add_argument("--n-total-folds", type=int, default=5)
    train_grp.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Subset of fold IDs to train/evaluate (defaults to 0..n_total_folds-1).",
    )
    train_grp.add_argument("--epochs", type=int, default=12)
    train_grp.add_argument("--batch-size", type=int, default=512)
    train_grp.add_argument("--eval-batch-size", type=int, default=1024)
    train_grp.add_argument("--lr-max", type=float, default=2e-3)
    train_grp.add_argument("--lr-min", type=float, default=2e-5)
    train_grp.add_argument("--weight-decay", type=float, default=0.02)
    train_grp.add_argument("--grad-clip", type=float, default=2.0)
    train_grp.add_argument("--patience", type=int, default=4)
    train_grp.add_argument("--corr-weight", type=float, default=0.15)
    train_grp.add_argument("--ema-decay-max", type=float, default=0.998)
    train_grp.add_argument("--bn-resync-batches", type=int, default=32)
    train_grp.add_argument("--final-bn-batches", type=int, default=64)
    train_grp.add_argument("--num-workers", type=int, default=4)
    train_grp.add_argument("--seed", type=int, default=42)
    train_grp.add_argument("--log-interval-sec", type=float, default=30.0)
    train_grp.add_argument("--seq-len", type=int, default=600)
    train_grp.add_argument("--cell-type", type=str, default="K562")
    train_grp.add_argument("--device", type=str, default="auto")
    train_grp.add_argument(
        "--arch-config-json",
        type=Path,
        default=None,
        help="Optional HelixaArchConfig JSON file (defaults to official 517,143-param arch).",
    )
    train_grp.add_argument(
        "--resume",
        action="store_true",
        help="Skip folds already saved under <output-dir>/folds/fold<k> and reload them.",
    )
    train_grp.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate the existing ensemble at --output-dir.",
    )

    # PARM & Helixa comparison options
    eval_grp = parser.add_argument_group("PARM & Helixa comparison options")
    eval_grp.add_argument(
        "--reference-helixa-dir",
        type=Path,
        default=default_ref,
        help="Optional published Helixa K562 safetensors dir for live head-to-head bootstrap.",
    )
    eval_grp.add_argument(
        "--no-reference-helixa",
        action="store_true",
        help="Disable live evaluation of --reference-helixa-dir on the test split.",
    )
    eval_grp.add_argument(
        "--parm-preds",
        type=Path,
        default=None,
        help="Optional PARM test-fold predictions (.npy, .npz, or .tsv[.gz]) for live bootstrap.",
    )
    eval_grp.add_argument(
        "--parm-preds-key",
        type=str,
        default=None,
        help=(
            "Optional array/column key inside --parm-preds "
            "(.npz defaults to pretrained_parm_ens)."
        ),
    )
    eval_grp.add_argument("--bootstrap-resamples", type=int, default=5000)
    eval_grp.add_argument("--gse-ism-tsv", type=Path, default=None)
    eval_grp.add_argument("--gse-motif-tsv", type=Path, default=None)
    eval_grp.add_argument("--gse-synth-tsv", type=Path, default=None)
    eval_grp.add_argument(
        "--max-helixa-drop",
        type=float,
        default=0.005,
        help="Max allowed Pearson r drop vs published Helixa K562 before failing gate.",
    )
    eval_grp.add_argument(
        "--cleanroom-parm-margin",
        type=float,
        default=0.0,
        help="Allowed tolerance below Clean-Room PARM Fold 0 frag r (0.85627) for Fold 0 gate.",
    )
    eval_grp.add_argument(
        "--skip-gates",
        action="store_true",
        help="Do not fail exit code on PARM/Helixa acceptance gates (useful for synthetic tests).",
    )
    return parser


def run_benchmark(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    _configure_helixa_import(args.helixa_src)

    import torch

    import helixa
    from helixa.config import HelixaArchConfig, HelixaEnsembleConfig
    from helixa.eval import _aggregate_by_feat_id, predict_csr_ensemble
    from helixa.model import HelixaEnsemble, count_parameters, resolve_device_and_amp
    from helixa.plot import plot_training_curves, plot_validation_scatter
    from helixa.train import TrainConfig, _train_fold_core

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = out_dir / "folds"
    perf_dir = out_dir / "performance_stats"
    perf_dir.mkdir(parents=True, exist_ok=True)

    selected_folds = (
        list(args.folds) if args.folds is not None else list(range(args.n_total_folds))
    )
    for k in selected_folds:
        if k < 0 or k >= args.n_total_folds:
            raise ValueError(f"Fold ID {k} out of range [0, {args.n_total_folds - 1}].")

    if args.arch_config_json is not None:
        arch_data = json.loads(Path(args.arch_config_json).read_text(encoding="utf-8"))
        arch_cfg = HelixaArchConfig.model_validate(arch_data)
    else:
        arch_cfg = HelixaArchConfig(seq_len=args.seq_len)

    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr_max=args.lr_max,
        lr_min=args.lr_min,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        patience=args.patience,
        corr_weight=args.corr_weight,
        ema_decay_max=args.ema_decay_max,
        bn_resync_batches=args.bn_resync_batches,
        final_bn_batches=args.final_bn_batches,
        num_workers=args.num_workers,
        seed=args.seed,
        cell_type=args.cell_type,
        log_interval_sec=args.log_interval_sec,
    )

    dev, use_amp, amp_dtype = resolve_device_and_amp(args.device)
    git_meta = _git_info(_default_repo_root())
    print(f"Helixa K562 Full-Training Benchmark ({git_meta['branch']} @ {git_meta['commit']})")
    print(f"  helixa.__file__ = {helixa.__file__}")
    print(f"  device          = {dev} (use_amp={use_amp}, amp_dtype={amp_dtype})")
    print(f"  output_dir      = {out_dir}")
    print(f"  folds           = {selected_folds} (total={args.n_total_folds})")

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # 1. Load datasets
    t_load0 = time.perf_counter()
    if args.eval_only:
        test_bundle = _load_test_only(args, seq_len=arch_cfg.seq_len)
        combined = None
        fold_assignments = None
    else:
        combined, fold_assignments, test_bundle = _load_k562_datasets(
            args, n_total_folds=args.n_total_folds, seq_len=arch_cfg.seq_len
        )
    load_sec = time.perf_counter() - t_load0

    # 2. Train or reload folds
    t_train0 = time.perf_counter()
    fold_summaries: list[dict[str, Any]] = []
    if args.eval_only:
        ensemble = HelixaEnsemble.from_pretrained(out_dir, device=args.device)
        selected_folds = list(ensemble.fold_ids)
        for k in selected_folds:
            hp = out_dir / f"history_fold{k}.json"
            if hp.exists():
                fold_summaries.append(json.loads(hp.read_text(encoding="utf-8")))
        n_params = int(ensemble.config.n_params)
    else:
        assert combined is not None and fold_assignments is not None
        cpu_models = []
        for k in selected_folds:
            f_dir = folds_dir / f"fold{k}"
            f_cfg = f_dir / "config.json"
            f_hist = f_dir / "history.json"
            if args.resume and f_cfg.exists() and f_hist.exists():
                print(f"\n[Fold {k}] Resuming from saved checkpoint {f_dir}")
                loaded = HelixaEnsemble.from_pretrained(f_dir, device="cpu")
                summary = dict(json.loads(f_hist.read_text(encoding="utf-8")))
                summary["resumed"] = True
                cpu_models.append(loaded.models[0])
                fold_summaries.append(summary)
                continue

            val_idx = np.flatnonzero(fold_assignments == k)
            tr_idx = np.flatnonzero(fold_assignments != k)
            if len(tr_idx) == 0 or len(val_idx) == 0:
                raise ValueError(
                    f"Fold {k} has empty split (train={len(tr_idx)}, val={len(val_idx)})."
                )
            print(
                f"\n[Fold {k}] Training on {len(tr_idx):,} fragments, "
                f"validating on {len(val_idx):,} fragments ({train_cfg.epochs} epochs)..."
            )
            wrapped, summary, va_preds = _train_fold_core(
                train_data=combined,
                val_data=combined,
                fold=k,
                arch_cfg=arch_cfg,
                train_cfg=train_cfg,
                device=args.device,
                train_indices=tr_idx,
                val_indices=val_idx,
            )
            summary["resumed"] = False
            fold_summaries.append(summary)

            # Save individual fold immediately for safe resumability
            wrapped.net.to("cpu")
            wrapped.device = torch.device("cpu")
            single_ens = HelixaEnsemble(
                models=[wrapped],
                config=HelixaEnsembleConfig(
                    cell_type=train_cfg.cell_type,
                    adaptor_5p=train_cfg.adaptor_5p,
                    adaptor_3p=train_cfg.adaptor_3p,
                    n_params=count_parameters(wrapped.net),
                    arch=arch_cfg,
                    folds=[wrapped.metadata],
                ),
            )
            single_ens.save_pretrained(f_dir)
            hist_text = json.dumps(summary, indent=2) + "\n"
            f_hist.write_text(hist_text, encoding="utf-8")
            (out_dir / f"history_fold{k}.json").write_text(hist_text, encoding="utf-8")
            plot_training_curves(summary["history"], perf_dir / f"fold{k}_loss_per_epoch.png")
            plot_validation_scatter(
                combined.targets[val_idx],
                va_preds,
                summary["val_metrics"],
                f"Helixa ({train_cfg.cell_type}) Fold {k} — Validation Scatter",
                perf_dir / f"fold{k}_validation_scatter.png",
            )
            cpu_models.append(wrapped)
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            vm = summary["val_metrics"]
            pub = PUBLISHED_HELIXA_K562_VAL_FOLDS.get(k)
            pub_note = (
                f" (published={pub['pearson_r']:.5f}, "
                f"delta={vm['pearson_r'] - pub['pearson_r']:+.5f})"
                if pub
                else ""
            )
            print(
                f"[Fold {k}] Done in {summary['total_train_sec']:.1f}s | "
                f"best_ep={summary['best_epoch']} | val_r={vm['pearson_r']:.5f}{pub_note} | "
                f"val_rmse={vm['rmse']:.5f}"
            )

        n_params = count_parameters(cpu_models[0].net)
        unified = HelixaEnsemble(
            models=cpu_models,
            config=HelixaEnsembleConfig(
                cell_type=train_cfg.cell_type,
                adaptor_5p=train_cfg.adaptor_5p,
                adaptor_3p=train_cfg.adaptor_3p,
                n_params=n_params,
                arch=arch_cfg,
                folds=[m.metadata for m in cpu_models],
            ),
        )
        unified.save_pretrained(out_dir)
        overall_cv = {
            "cell_type": train_cfg.cell_type,
            "n_folds": len(selected_folds),
            "n_params": n_params,
            "mean_val_pearson_r": round(
                float(np.mean([s["val_metrics"]["pearson_r"] for s in fold_summaries])), 5
            ),
            "folds": fold_summaries,
        }
        (out_dir / "kfold_summary.json").write_text(
            json.dumps(overall_cv, indent=2) + "\n", encoding="utf-8"
        )
        # Reload unified bundle on target device for clean inference benchmarking
        del unified, cpu_models
        gc.collect()
        ensemble = HelixaEnsemble.from_pretrained(out_dir, device=args.device)

    train_total_sec = time.perf_counter() - t_train0

    # 3. Held-out test evaluation + per-fold test metrics + live PARM/Helixa bootstrap
    t_eval0 = time.perf_counter()
    test_metrics: dict[str, Any] | None = None
    per_fold_test_metrics: dict[str, dict[str, Any]] = {}
    ref_live_metrics: dict[str, Any] | None = None
    boot_vs_ref: dict[str, Any] | None = None
    boot_vs_parm: dict[str, Any] | None = None

    if test_bundle is not None:
        print(
            f"\n[Eval] Evaluating {len(selected_folds)}-fold ensemble on "
            f"{len(test_bundle):,} test fragments..."
        )
        eval_dir = out_dir / "test_eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        # Single inference pass yields both ensemble and per-fold predictions
        ens_mean_preds, fold_preds = predict_csr_ensemble(
            ensemble,
            test_bundle,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
        )
        test_metrics = {
            "cell_type": ensemble.cell_type,
            "folds": ensemble.fold_ids,
            **_compute_split_metrics(test_bundle, ens_mean_preds),
        }
        for idx, fid in enumerate(ensemble.fold_ids):
            per_fold_test_metrics[str(fid)] = _compute_split_metrics(test_bundle, fold_preds[idx])

        # Save standard evaluation artifacts (metrics JSON, predictions.tsv.gz, scatter plots)
        y_true_t = test_bundle.targets.astype(np.float64)
        pred_df = pd.DataFrame(
            {
                "y_true": y_true_t,
                "y_pred": ens_mean_preds,
                "y_pred_std": (
                    fold_preds.std(axis=0, ddof=0)
                    if fold_preds.shape[0] > 1
                    else np.zeros_like(ens_mean_preds)
                ),
            }
        )
        if test_bundle.feat_ids is not None:
            pred_df["feat_id"] = test_bundle.feat_ids
        if test_bundle.sense is not None:
            pred_df["sense"] = test_bundle.sense
        if test_bundle.feat_type is not None:
            pred_df["feat_type"] = test_bundle.feat_type
        pred_df.to_csv(
            eval_dir / "predictions.tsv.gz",
            sep="\t",
            index=False,
            compression={"method": "gzip", "compresslevel": 1},
        )
        plot_validation_scatter(
            y_true_t,
            ens_mean_preds,
            test_metrics["fragment_all"],
            f"Helixa ({ensemble.cell_type}) — Fragment-Level Test Evaluation",
            eval_dir / "fragment_scatter.png",
        )
        if test_bundle.feat_ids is not None and "feature_all" in test_metrics:
            agg_yt, agg_yp, _ = _aggregate_by_feat_id(
                test_bundle.feat_ids, y_true_t, ens_mean_preds
            )
            plot_validation_scatter(
                agg_yt,
                agg_yp,
                test_metrics["feature_all"],
                f"Helixa ({ensemble.cell_type}) — Feature-Aggregated Test Evaluation",
                eval_dir / "feature_scatter.png",
            )
        (eval_dir / "eval_metrics.json").write_text(
            json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8"
        )

        # Live comparison against published hf_release/helixa-k562 weights
        if not args.no_reference_helixa and args.reference_helixa_dir is not None:
            ref_dir = Path(args.reference_helixa_dir).resolve()
            if (ref_dir / "config.json").exists():
                print(f"[Eval] Running live head-to-head comparison vs {ref_dir}...")
                ref_ens = HelixaEnsemble.from_pretrained(ref_dir, device=args.device)
                ref_mean_preds, _ = predict_csr_ensemble(
                    ref_ens,
                    test_bundle,
                    batch_size=args.eval_batch_size,
                    num_workers=args.num_workers,
                )
                ref_live_metrics = _compute_split_metrics(test_bundle, ref_mean_preds)
                boot_vs_ref = _compute_clustered_bootstrap_pair(
                    test_bundle,
                    ens_mean_preds,
                    ref_mean_preds,
                    n_resamples=args.bootstrap_resamples,
                    seed=args.seed,
                )
                del ref_ens

        # Optional live comparison against external PARM predictions
        if args.parm_preds is not None:
            parm_arr = _load_external_predictions(
                Path(args.parm_preds).resolve(),
                expected_len=len(test_bundle),
                key=args.parm_preds_key,
            )
            print(f"[Eval] Running live clustered paired bootstrap vs PARM ({args.parm_preds})...")
            boot_vs_parm = _compute_clustered_bootstrap_pair(
                test_bundle,
                ens_mean_preds,
                parm_arr,
                n_resamples=args.bootstrap_resamples,
                seed=args.seed,
            )

    # 4. Optional downstream GSE301246 suites (Benchmarks 2, 3, 4)
    extra_suites = _evaluate_extra_gse_suites(ensemble, args, batch_size=args.eval_batch_size)
    eval_sec = time.perf_counter() - t_eval0

    peak_cuda_mb: float | None = None
    if dev.type == "cuda":
        peak_cuda_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)

    report: dict[str, Any] = {
        "meta": {
            **git_meta,
            "helixa_file": str(helixa.__file__),
            "device": str(dev),
            "use_amp": bool(use_amp),
            "amp_dtype": str(amp_dtype),
            "n_params": int(n_params),
            "load_sec": round(load_sec, 2),
            "train_total_sec": round(train_total_sec, 2),
            "eval_sec": round(eval_sec, 2),
            "peak_cuda_mb": round(peak_cuda_mb, 1) if peak_cuda_mb is not None else None,
            "train_config": train_cfg.model_dump(),
            "arch_config": arch_cfg.model_dump(),
        },
        "trained_folds": selected_folds,
        "fold_summaries": fold_summaries,
        "test_metrics": test_metrics,
        "per_fold_test_metrics": per_fold_test_metrics,
        "reference_helixa_live_test_metrics": ref_live_metrics,
        "bootstrap_vs_reference_helixa": boot_vs_ref,
        "bootstrap_vs_parm": boot_vs_parm,
        "extra_gse_suites": extra_suites,
        "gates_skipped": bool(args.skip_gates),
    }

    if args.skip_gates:
        gates: list[dict[str, Any]] = []
    else:
        gates = evaluate_parm_and_helixa_gates(
            report,
            max_helixa_drop=args.max_helixa_drop,
            cleanroom_parm_margin=args.cleanroom_parm_margin,
        )
    report["gates"] = gates

    md_text = format_markdown_report(report)
    (out_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "benchmark_report.md").write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    exit_code = 0 if (args.skip_gates or all(g["passed"] for g in gates)) else 1
    return exit_code, report


def _load_test_only(args: argparse.Namespace, seq_len: int) -> Any | None:
    from helixa.data import load_bed_fasta_dataset, load_csr_dir, load_tsv_dataset

    if args.csr_dir is not None and args.test_split:
        csr_dir = Path(args.csr_dir).resolve()
        if _csr_split_exists(csr_dir, args.test_split):
            return load_csr_dir(csr_dir, [args.test_split])
    if args.test_bed is not None or args.bed_dir is not None:
        test_bed = (
            Path(args.test_bed).resolve()
            if args.test_bed is not None
            else _discover_bed_file(Path(args.bed_dir).resolve(), args.test_split)
        )
        if test_bed is not None:
            if args.reference_fasta is None:
                raise ValueError("--reference-fasta is required to load test BED.")
            return load_bed_fasta_dataset(
                test_bed,
                Path(args.reference_fasta).resolve(),
                target_col=args.target_col,
                seq_len=seq_len,
                max_rows=args.max_rows,
            )
    if args.test_tsv is not None:
        return load_tsv_dataset(
            Path(args.test_tsv).resolve(),
            seq_col=args.seq_col,
            target_col=args.target_col,
            feat_col=args.feat_col,
            sense_col=args.sense_col,
            feat_type_col=args.feat_type_col,
            seq_len=seq_len,
            max_rows=args.max_rows,
        )
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    exit_code, _ = run_benchmark(args)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
