#!/usr/bin/env python3
"""Controlled single-fold A/B speedup benchmark: ``main`` vs ``perf/speedup-review``.

Runs both codebases back-to-back on the **exact same GPU/CPU**, **exact same K562 Fold-0 split**,
and **exact same hyperparameters** in two isolated Python subprocesses so hardware differences
are completely eliminated and the pure software speedup is measured phase by phase:

1. BED + Reference FASTA loading (``load_bed_fasta_dataset`` on ``fold0``, when BEDs provided)
2. Training loop (Epoch 1 warmup vs Epoch 2+ steady-state, separated from BN resync & validation)
3. Post-epoch BN resync (``_resync_bn``), validation inference (``_predict_raw_csr``), & metrics
4. Full ``train_single_fold`` wall time (including final BN resync, calibration, export, plots)
5. Held-out test evaluation (1-fold newly trained + optional 5-fold ``hf_release/helixa-k562``)
6. 5,000-resample clustered paired bootstrap (``paired_cluster_bootstrap_pearson``)
7. Numerical parity check across train loss, validation metrics, and test predictions

Supports running **locally** or directly on **Google Colab** (``--colab --gpu A100|L4``,
infinite fixed-30s retry until acquired or Ctrl+C, ``--timeout 0``, 45s GPU heartbeats,
5-min CCU tracking, ``--download-gse301246``, and guaranteed VM teardown).
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Isolated per-arm worker code (executed with PYTHONPATH=<arm_src>)
# ---------------------------------------------------------------------------

_AB_WORKER_CODE = r'''
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import helixa
import helixa.train as htrain
from helixa.config import HelixaArchConfig
from helixa.data import (
    load_bed_fasta_dataset,
    load_csr_dir,
    load_tsv_dataset,
)
from helixa.eval import (
    compute_regression_metrics,
    evaluate_test_fold,
    paired_cluster_bootstrap_pearson,
    predict_csr_ensemble,
)
from helixa.model import HelixaEnsemble
from helixa.train import TrainConfig, train_single_fold

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
arm = cfg["arm"]
out_dir = Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


print(
    f"\n================ [{arm}] helixa={helixa.__file__} ================",
    flush=True,
)
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()
else:
    gpu_name = "CPU"

timings: dict[str, float] = {}
details: dict[str, object] = {
    "arm": arm,
    "helixa_file": str(helixa.__file__),
    "gpu_name": gpu_name,
    "torch_version": torch.__version__,
}

# 1. Optional BED + FASTA single-fold loader benchmark (cold read)
if cfg.get("bench_bed_path") and cfg.get("bench_ref_fasta"):
    print(f"[{arm}] Benchmarking load_bed_fasta_dataset on {cfg['bench_bed_path']}...", flush=True)
    t0 = time.perf_counter()
    b_bed = load_bed_fasta_dataset(
        cfg["bench_bed_path"],
        cfg["bench_ref_fasta"],
        target_col=cfg["target_col"],
        seq_len=int(cfg["arch"]["seq_len"]),
        max_rows=cfg.get("max_rows"),
    )
    timings["bed_load_fold_sec"] = round(time.perf_counter() - t0, 3)
    details["bed_load_n"] = len(b_bed)
    del b_bed

# 2. Load shared CSR (or TSV) splits for identical training/val/test inputs
t0 = time.perf_counter()
if cfg.get("csr_dir"):
    csr_dir = Path(cfg["csr_dir"])
    train_splits = cfg["train_splits"]
    val_split = cfg["val_split"]
    test_split = cfg.get("test_split")
    tr_bundle = load_csr_dir(csr_dir, train_splits)
    va_bundle = load_csr_dir(csr_dir, [val_split])
    te_bundle = (
        load_csr_dir(csr_dir, [test_split])
        if test_split and (csr_dir / f"{test_split}_seq.npy").exists()
        else None
    )
elif cfg.get("train_tsv"):
    seq_len = int(cfg["arch"]["seq_len"])
    all_b = load_tsv_dataset(
        cfg["train_tsv"],
        seq_col=cfg["seq_col"],
        target_col=cfg["target_col"],
        feat_col=cfg["feat_col"],
        sense_col=cfg["sense_col"],
        feat_type_col=cfg["feat_type_col"],
        seq_len=seq_len,
        max_rows=cfg.get("max_rows"),
    )
    from helixa.data import subset_bundle
    from helixa.train import _assign_kfold_indices

    fids = _assign_kfold_indices(all_b, n_folds=int(cfg["n_total_folds"]), seed=int(cfg["seed"]))
    fold_id = int(cfg["fold"])
    tr_bundle = subset_bundle(all_b, np.flatnonzero(fids != fold_id))
    va_bundle = subset_bundle(all_b, np.flatnonzero(fids == fold_id))
    te_bundle = (
        load_tsv_dataset(
            cfg["test_tsv"],
            seq_col=cfg["seq_col"],
            target_col=cfg["target_col"],
            feat_col=cfg["feat_col"],
            sense_col=cfg["sense_col"],
            feat_type_col=cfg["feat_type_col"],
            seq_len=seq_len,
            max_rows=cfg.get("max_rows"),
        )
        if cfg.get("test_tsv")
        else None
    )
else:
    raise ValueError("Worker requires csr_dir or train_tsv.")

timings["csr_load_sec"] = round(time.perf_counter() - t0, 3)
details["n_train"] = len(tr_bundle)
details["n_val"] = len(va_bundle)
details["n_test"] = len(te_bundle) if te_bundle is not None else 0
print(
    f"[{arm}] Loaded train={len(tr_bundle):,}, val={len(va_bundle):,}, "
    f"test={details['n_test']:,} in {timings['csr_load_sec']:.2f}s",
    flush=True,
)

# 3. Instrument _resync_bn, _predict_raw_csr, compute_regression_metrics for phase timings
bn_calls: list[float] = []
val_calls: list[float] = []
metric_calls: list[float] = []
metric_end_ts: list[float] = []

orig_resync = htrain._resync_bn
orig_predict = htrain._predict_raw_csr
orig_metrics = htrain.compute_regression_metrics


def _timed_resync(*args, **kwargs):
    _sync()
    ts = time.perf_counter()
    res = orig_resync(*args, **kwargs)
    _sync()
    bn_calls.append(time.perf_counter() - ts)
    return res


def _timed_predict(*args, **kwargs):
    _sync()
    ts = time.perf_counter()
    res = orig_predict(*args, **kwargs)
    _sync()
    val_calls.append(time.perf_counter() - ts)
    return res


def _timed_metrics(*args, **kwargs):
    ts = time.perf_counter()
    res = orig_metrics(*args, **kwargs)
    t_end = time.perf_counter()
    metric_calls.append(t_end - ts)
    metric_end_ts.append(t_end)
    return res


htrain._resync_bn = _timed_resync
htrain._predict_raw_csr = _timed_predict
htrain.compute_regression_metrics = _timed_metrics

arch_cfg = HelixaArchConfig.model_validate(cfg["arch"])
tcfg_kwargs = dict(cfg["train_cfg"])
if "log_interval_sec" not in TrainConfig.model_fields:
    tcfg_kwargs.pop("log_interval_sec", None)
train_cfg = TrainConfig(**tcfg_kwargs)

_sync()
t_tr0 = time.perf_counter()
summary = train_single_fold(
    train_data=tr_bundle,
    val_data=va_bundle,
    output_dir=out_dir / "model",
    fold=int(cfg["fold"]),
    arch_cfg=arch_cfg,
    train_cfg=train_cfg,
    device=cfg["device"],
)
_sync()
timings["total_train_single_fold_sec"] = round(time.perf_counter() - t_tr0, 3)

htrain._resync_bn = orig_resync
htrain._predict_raw_csr = orig_predict
htrain.compute_regression_metrics = orig_metrics

hist = summary["history"]
n_ep = len(hist)
epoch_breakdown = []
prev_ts = t_tr0
for i in range(n_ep):
    ep_hi_res = (metric_end_ts[i] - prev_ts) if i < len(metric_end_ts) else 0.0
    if i < len(metric_end_ts):
        prev_ts = metric_end_ts[i]
    raw_ep = float(hist[i]["epoch_sec"])
    ep_s = raw_ep if raw_ep >= 1.0 else max(ep_hi_res, 1e-4)
    bn_s = float(bn_calls[i]) if i < len(bn_calls) else 0.0
    val_s = float(val_calls[i]) if i < len(val_calls) else 0.0
    met_s = float(metric_calls[i]) if i < len(metric_calls) else 0.0
    tr_s = max(1e-4, ep_s - bn_s - val_s - met_s)
    epoch_breakdown.append(
        {
            "epoch": i + 1,
            "epoch_sec": round(ep_s, 3),
            "train_loop_sec": round(tr_s, 3),
            "train_frag_per_sec": round(len(tr_bundle) / max(tr_s, 1e-6), 1),
            "bn_resync_sec": round(bn_s, 3),
            "val_predict_sec": round(val_s, 3),
            "val_metrics_sec": round(met_s, 3),
            "train_loss": float(hist[i]["train_loss"]),
            "val_pearson_r": float(hist[i]["val_pearson_r"]),
        }
    )

details["epochs"] = epoch_breakdown
details["val_metrics"] = summary["val_metrics"]
details["best_epoch"] = int(summary["best_epoch"])
details["final_bn_sec"] = round(float(bn_calls[-1]), 3) if len(bn_calls) > n_ep else 0.0
details["final_val_sec"] = round(float(val_calls[-1]), 3) if len(val_calls) > n_ep else 0.0

# Steady-state summary (Epoch 2..N if >=2 epochs, else Epoch 1)
steady = epoch_breakdown[1:] if len(epoch_breakdown) >= 2 else epoch_breakdown
timings["ep1_total_sec"] = epoch_breakdown[0]["epoch_sec"]
timings["steady_epoch_sec"] = round(float(np.mean([e["epoch_sec"] for e in steady])), 3)
timings["steady_train_loop_sec"] = round(float(np.mean([e["train_loop_sec"] for e in steady])), 3)
timings["steady_train_frag_per_sec"] = round(
    float(np.mean([e["train_frag_per_sec"] for e in steady])), 1
)
timings["steady_bn_resync_sec"] = round(float(np.mean([e["bn_resync_sec"] for e in steady])), 3)
timings["steady_val_predict_sec"] = round(
    float(np.mean([e["val_predict_sec"] for e in steady])), 3
)
timings["steady_val_metrics_sec"] = round(
    float(np.mean([e["val_metrics_sec"] for e in steady])), 3
)
timings["steady_val_total_sec"] = round(
    timings["steady_bn_resync_sec"]
    + timings["steady_val_predict_sec"]
    + timings["steady_val_metrics_sec"],
    3,
)

# 4. Held-out test evaluation (1-fold newly trained + optional 5-fold hf_release/helixa-k562)
if te_bundle is not None:
    ens_1f = HelixaEnsemble.from_pretrained(out_dir / "model", device=cfg["device"])
    _sync()
    t0 = time.perf_counter()
    te_m_1f = evaluate_test_fold(
        ens_1f,
        te_bundle,
        out_dir / "eval_1fold",
        batch_size=int(cfg["train_cfg"]["eval_batch_size"]),
        num_workers=int(cfg["train_cfg"]["num_workers"]),
    )
    _sync()
    timings["eval_test_1fold_sec"] = round(time.perf_counter() - t0, 3)
    details["test_metrics_1fold"] = te_m_1f
    del ens_1f

    ref_dir = cfg.get("reference_helixa_dir")
    if ref_dir and (Path(ref_dir) / "config.json").exists():
        ens_5f = HelixaEnsemble.from_pretrained(ref_dir, device=cfg["device"])
        # Warmup one tiny batch? No, measure full cold-to-done evaluate_test_fold
        _sync()
        t0 = time.perf_counter()
        te_m_5f = evaluate_test_fold(
            ens_5f,
            te_bundle,
            out_dir / "eval_5fold_ref",
            batch_size=int(cfg["train_cfg"]["eval_batch_size"]),
            num_workers=int(cfg["train_cfg"]["num_workers"]),
        )
        _sync()
        timings["eval_test_5fold_k562_sec"] = round(time.perf_counter() - t0, 3)
        details["test_metrics_5fold_ref"] = te_m_5f

        # Also time pure predict_csr_ensemble (warm cache) + 5,000-resample clustered bootstrap
        _sync()
        t0 = time.perf_counter()
        p5_mean, _ = predict_csr_ensemble(
            ens_5f,
            te_bundle,
            batch_size=int(cfg["train_cfg"]["eval_batch_size"]),
            num_workers=int(cfg["train_cfg"]["num_workers"]),
        )
        _sync()
        timings["predict_csr_5fold_warm_sec"] = round(time.perf_counter() - t0, 3)
        np.save(out_dir / "ref_5fold_preds.npy", p5_mean)
        del ens_5f

        if te_bundle.feat_ids is not None and len(np.unique(te_bundle.feat_ids)) >= 2:
            rng = np.random.default_rng(123)
            p_alt = p5_mean + rng.normal(0.0, 0.15, size=len(p5_mean))
            t0 = time.perf_counter()
            boot = paired_cluster_bootstrap_pearson(
                te_bundle.targets.astype(np.float64),
                p5_mean,
                p_alt,
                te_bundle.feat_ids,
                n_resamples=int(cfg["bootstrap_resamples"]),
                seed=42,
            )
            timings["bootstrap_5k_sec"] = round(time.perf_counter() - t0, 3)
            details["bootstrap_sample"] = boot

if torch.cuda.is_available():
    details["peak_cuda_mb"] = round(float(torch.cuda.max_memory_allocated()) / (1024.0**2), 1)
else:
    details["peak_cuda_mb"] = None

result = {"timings": timings, "details": details}
(out_dir / "arm_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(
    f"[{arm}] Done | steady_epoch={timings['steady_epoch_sec']:.2f}s "
    f"(train={timings['steady_train_loop_sec']:.2f}s @ "
    f"{timings['steady_train_frag_per_sec']:,.0f} frag/s, "
    f"val+bn={timings['steady_val_total_sec']:.2f}s)",
    flush=True,
)
'''


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _default_worktree_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_main_root(wt_root: Path) -> Path:
    if wt_root.parent.name == ".worktrees":
        return wt_root.parents[1]
    return wt_root


def _default_ref_helixa_dir(wt_root: Path) -> Path | None:
    cands = (
        wt_root / "hf_release" / "helixa-k562",
        _default_main_root(wt_root) / "hf_release" / "helixa-k562",
    )
    for cand in cands:
        if (cand / "config.json").exists():
            return cand
    return None


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _discover_bed_file(bed_dir: Path, split_name: str) -> Path | None:
    for name in (
        f"GSE301246_v2_MH4_{split_name}.bed.gz",
        f"GSE301246_v2_MH4_{split_name}.bed",
        f"GSE301246_PARM_Training_Library_v2_MH4_normalized_{split_name}.bed.gz",
        f"GSE301246_PARM_Training_Library_v2_MH4_normalized_{split_name}.bed",
        f"{split_name}.bed.gz",
        f"{split_name}.bed",
    ):
        cand = bed_dir / name
        if cand.exists():
            return cand
    return None


def _prepare_csr_cache_from_beds(
    opt_src: Path,
    bed_dir: Path,
    ref_fasta: Path,
    csr_cache_dir: Path,
    *,
    n_total_folds: int,
    fold_prefix: str,
    test_split: str,
    target_col: str,
    seq_len: int,
    max_rows: int | None,
) -> Path | None:
    """Pre-encode BED splits once into CSR cache using opt_src; return fold0 BED path."""
    csr_cache_dir.mkdir(parents=True, exist_ok=True)
    splits: list[tuple[str, Path]] = []
    fold0_bed: Path | None = None
    for k in range(n_total_folds):
        sname = f"{fold_prefix}{k}"
        found = _discover_bed_file(bed_dir, sname)
        if found is None:
            raise FileNotFoundError(f"Could not find BED file for '{sname}' in {bed_dir}")
        if k == 0:
            fold0_bed = found
        splits.append((sname, found))
    if test_split:
        tb = _discover_bed_file(bed_dir, test_split)
        if tb is not None:
            splits.append((test_split, tb))

    missing = [
        (sname, str(bp))
        for sname, bp in splits
        if not (
            (csr_cache_dir / f"{sname}_seq.npy").exists()
            and (csr_cache_dir / f"{sname}_offsets.npy").exists()
            and (csr_cache_dir / f"{sname}_targets.npy").exists()
        )
    ]
    if missing:
        print(
            f"[{_utc_now()}] Pre-encoding {len(missing)} BED split(s) to shared CSR cache "
            f"{csr_cache_dir}...",
            flush=True,
        )
        prep_code = (
            "import json, pathlib, numpy as np\n"
            "from helixa.data import load_bed_fasta_dataset\n"
            f"missing = {missing!r}\n"
            f"out = pathlib.Path({str(csr_cache_dir)!r})\n"
            f"ref = {str(ref_fasta)!r}\n"
            "for sname, bp in missing:\n"
            "    b = load_bed_fasta_dataset(\n"
            f"        bp, ref, target_col={target_col!r}, seq_len={int(seq_len)}, "
            f"max_rows={max_rows!r}\n"
            "    )\n"
            "    np.save(out / f'{sname}_seq.npy', b.seq_concat)\n"
            "    np.save(out / f'{sname}_offsets.npy', b.offsets)\n"
            "    np.save(out / f'{sname}_targets.npy', b.targets)\n"
            "    if b.feat_ids is not None:\n"
            "        np.save(out / f'{sname}_feat_ids.npy', b.feat_ids)\n"
            "    if b.sense is not None:\n"
            "        np.save(out / f'{sname}_sense.npy', b.sense)\n"
            "    if b.feat_type is not None:\n"
            "        np.save(out / f'{sname}_feattype.npy', b.feat_type)\n"
            "    if b.feat_names is not None:\n"
            "        (out / f'{sname}_feat_names.json').write_text(json.dumps(b.feat_names))\n"
            "    print(f'  [csr-cache] {sname}: {len(b):,} fragments', flush=True)\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(opt_src)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run([sys.executable, "-u", "-c", prep_code], env=env, check=True)
    return fold0_bed


def _run_arm_subprocess(src_dir: Path, cfg_path: Path) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_dir.resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("MPLCONFIGDIR", "/tmp/helixa_mpl_cache")
    subprocess.run(
        [sys.executable, "-u", "-c", _AB_WORKER_CODE, str(cfg_path)],
        env=env,
        check=True,
    )
    out_dir = Path(json.loads(cfg_path.read_text(encoding="utf-8"))["out_dir"])
    return dict(json.loads((out_dir / "arm_result.json").read_text(encoding="utf-8")))


def build_ab_report(
    base_res: dict[str, Any],
    opt_res: dict[str, Any],
    *,
    fold: int,
    epochs: int,
    prev_l4_epoch_sec: float | None = 1168.0,
    prev_l4_train_sec: float | None = 1058.5,
    prev_l4_val_sec: float | None = 109.5,
    ref_pred_diff: float | None = None,
) -> tuple[dict[str, Any], str]:
    """Assemble structured JSON + Markdown A/B speedup & parity comparison."""
    bt = base_res["timings"]
    ot = opt_res["timings"]
    bd = base_res["details"]
    od = opt_res["details"]

    metrics_order = [
        ("bed_load_fold_sec", "BED + FASTA Load (`fold0`)"),
        ("ep1_total_sec", "Epoch 1 Total (warmup)"),
        ("steady_train_loop_sec", "Steady-State Train Loop / Epoch"),
        ("steady_bn_resync_sec", "Steady-State BN Resync / Epoch"),
        ("steady_val_predict_sec", "Steady-State Validation Inference / Epoch"),
        ("steady_val_metrics_sec", "Steady-State Validation Metrics / Epoch"),
        ("steady_val_total_sec", "Steady-State Val + BN + Metrics / Epoch"),
        ("steady_epoch_sec", "Steady-State Full Epoch"),
        ("total_train_single_fold_sec", f"Full `train_single_fold` ({epochs} ep + export)"),
        ("eval_test_1fold_sec", "Held-Out Test Eval (1-fold)"),
        ("eval_test_5fold_k562_sec", "Held-Out Test Eval (5-fold `helixa-k562`)"),
        ("predict_csr_5fold_warm_sec", "Warm 5-Fold `predict_csr_ensemble`"),
        ("bootstrap_5k_sec", "5,000-Resample Clustered Bootstrap"),
    ]

    comparisons: list[dict[str, Any]] = []
    for key, label in metrics_order:
        if key in bt and key in ot and float(ot[key]) > 0.0:
            b_val = float(bt[key])
            o_val = float(ot[key])
            sp = b_val / o_val
            saved = b_val - o_val
            comparisons.append(
                {
                    "key": key,
                    "label": label,
                    "baseline_sec": round(b_val, 3),
                    "optimized_sec": round(o_val, 3),
                    "speedup": round(sp, 3),
                    "saved_sec": round(saved, 3),
                    "pct_faster": round((1.0 - o_val / max(b_val, 1e-9)) * 100.0, 2),
                }
            )

    # Projected 12-epoch Fold 0 & 5-fold totals
    b_ep1, o_ep1 = float(bt["ep1_total_sec"]), float(ot["ep1_total_sec"])
    b_st, o_st = float(bt["steady_epoch_sec"]), float(ot["steady_epoch_sec"])
    proj_12_base = b_ep1 + 11.0 * b_st
    proj_12_opt = o_ep1 + 11.0 * o_st

    # Hardware vs software attribution relative to prior unoptimized L4 run
    attribution: dict[str, Any] | None = None
    if prev_l4_epoch_sec and prev_l4_epoch_sec > 0 and b_st > 0 and o_st > 0:
        hw_epoch = prev_l4_epoch_sec / b_st
        sw_epoch = b_st / o_st
        tot_epoch = prev_l4_epoch_sec / o_st
        attribution = {
            "prev_l4_epoch_sec": prev_l4_epoch_sec,
            "same_gpu_base_epoch_sec": b_st,
            "same_gpu_opt_epoch_sec": o_st,
            "hardware_speedup_epoch": round(hw_epoch, 3),
            "software_speedup_epoch": round(sw_epoch, 3),
            "combined_speedup_epoch": round(tot_epoch, 3),
        }
        if prev_l4_train_sec and "steady_train_loop_sec" in bt and "steady_train_loop_sec" in ot:
            b_tr, o_tr = float(bt["steady_train_loop_sec"]), float(ot["steady_train_loop_sec"])
            if b_tr > 0 and o_tr > 0:
                attribution["hardware_speedup_train"] = round(prev_l4_train_sec / b_tr, 3)
                attribution["software_speedup_train"] = round(b_tr / o_tr, 3)
                attribution["combined_speedup_train"] = round(prev_l4_train_sec / o_tr, 3)
        if prev_l4_val_sec and "steady_val_total_sec" in bt and "steady_val_total_sec" in ot:
            b_va, o_va = float(bt["steady_val_total_sec"]), float(ot["steady_val_total_sec"])
            if b_va > 0 and o_va > 0:
                attribution["hardware_speedup_val"] = round(prev_l4_val_sec / b_va, 3)
                attribution["software_speedup_val"] = round(b_va / o_va, 3)
                attribution["combined_speedup_val"] = round(prev_l4_val_sec / o_va, 3)

    # Parity summary
    b_vm, o_vm = bd["val_metrics"], od["val_metrics"]
    parity: dict[str, Any] = {
        "val_pearson_r_base": b_vm["pearson_r"],
        "val_pearson_r_opt": o_vm["pearson_r"],
        "val_pearson_r_diff": round(abs(float(b_vm["pearson_r"]) - float(o_vm["pearson_r"])), 6),
        "val_rmse_diff": round(abs(float(b_vm["rmse"]) - float(o_vm["rmse"])), 6),
        "last_train_loss_diff": round(
            abs(float(bd["epochs"][-1]["train_loss"]) - float(od["epochs"][-1]["train_loss"])), 6
        ),
        "ref_5fold_max_pred_diff": round(ref_pred_diff, 8) if ref_pred_diff is not None else None,
    }

    report: dict[str, Any] = {
        "fold": fold,
        "epochs": epochs,
        "gpu_name": od["gpu_name"],
        "torch_version": od["torch_version"],
        "n_train": od["n_train"],
        "n_val": od["n_val"],
        "n_test": od["n_test"],
        "baseline": base_res,
        "optimized": opt_res,
        "comparisons": comparisons,
        "projected_12ep_fold_sec": {
            "baseline": round(proj_12_base, 1),
            "optimized": round(proj_12_opt, 1),
            "speedup": round(proj_12_base / max(proj_12_opt, 1e-6), 3),
            "saved_min_per_fold": round((proj_12_base - proj_12_opt) / 60.0, 2),
            "saved_min_5folds": round(5.0 * (proj_12_base - proj_12_opt) / 60.0, 2),
        },
        "attribution_vs_prev_l4": attribution,
        "parity": parity,
    }

    # Markdown formatting
    lines = [
        "# Controlled Single-Fold A/B Speedup Benchmark (`main` vs `perf/speedup-review`)\n",
        f"- **Hardware:** `{od['gpu_name']}` (PyTorch `{od['torch_version']}`)",
        (
            f"- **Split:** Fold `{fold}` "
            f"(`train={od['n_train']:,}`, `val={od['n_val']:,}`, `test={od['n_test']:,}`)"
        ),
        f"- **Epochs timed:** `{epochs}` (`ep1` warmup + steady-state)",
        f"- **Baseline (`main`):** `{bd['helixa_file']}` (peak VRAM `{bd['peak_cuda_mb']} MB`)",
        (
            f"- **Optimized (`perf/speedup-review`):** `{od['helixa_file']}` "
            f"(peak VRAM `{od['peak_cuda_mb']} MB`)\n"
        ),
        "## Phase-by-Phase Same-GPU Speedup (Pure Software Optimizations)\n",
        "| Phase | Baseline `main` (s) | Optimized (s) | Speedup | Time Saved |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for c in comparisons:
        lines.append(
            f"| {c['label']} | {c['baseline_sec']:,.2f} | {c['optimized_sec']:,.2f} | "
            f"**{c['speedup']:.2f}x** | {c['saved_sec']:+,.2f}s ({c['pct_faster']:+.1f}%) |"
        )

    lines.append(
        f"\n- **Steady-state training throughput:** "
        f"`{bt['steady_train_frag_per_sec']:,.0f}` → "
        f"**`{ot['steady_train_frag_per_sec']:,.0f} frag/s`** "
        f"(**{ot['steady_train_frag_per_sec'] / max(bt['steady_train_frag_per_sec'], 1e-6):.2f}x**)"
    )
    p12 = report["projected_12ep_fold_sec"]
    lines.append(
        f"- **Projected 12-epoch Fold {fold}:** `{p12['baseline'] / 60.0:.1f} min` → "
        f"**`{p12['optimized'] / 60.0:.1f} min`** (**{p12['speedup']:.2f}x**, "
        f"saves `{p12['saved_min_per_fold']:.1f} min/fold` / "
        f"`{p12['saved_min_5folds']:.1f} min` across 5 folds)"
    )

    if attribution is not None:
        lines.append("\n## Exact Hardware (A100 vs L4) × Software Attribution\n")
        lines.append(
            "| Component | Prev L4 `main` | Same-GPU `main` | Same-GPU Optimized "
            "| Hardware × | Software × | Combined × |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        if "hardware_speedup_train" in attribution:
            lines.append(
                f"| Train loop / epoch | {prev_l4_train_sec:.1f}s | "
                f"{bt['steady_train_loop_sec']:.1f}s | {ot['steady_train_loop_sec']:.1f}s | "
                f"**{attribution['hardware_speedup_train']:.2f}x** | "
                f"**{attribution['software_speedup_train']:.2f}x** | "
                f"**{attribution['combined_speedup_train']:.2f}x** |"
            )
        if "hardware_speedup_val" in attribution:
            lines.append(
                f"| Val + BN + metrics / epoch | {prev_l4_val_sec:.1f}s | "
                f"{bt['steady_val_total_sec']:.1f}s | {ot['steady_val_total_sec']:.1f}s | "
                f"**{attribution['hardware_speedup_val']:.2f}x** | "
                f"**{attribution['software_speedup_val']:.2f}x** | "
                f"**{attribution['combined_speedup_val']:.2f}x** |"
            )
        lines.append(
            f"| Full epoch (steady-state) | {prev_l4_epoch_sec:.1f}s | "
            f"{b_st:.1f}s | {o_st:.1f}s | "
            f"**{attribution['hardware_speedup_epoch']:.2f}x** | "
            f"**{attribution['software_speedup_epoch']:.2f}x** | "
            f"**{attribution['combined_speedup_epoch']:.2f}x** |"
        )

    lines.append("\n## Numerical Parity (`main` vs `perf/speedup-review`)\n")
    lines.append(
        f"- **Val Pearson *r*:** `{parity['val_pearson_r_base']:.5f}` vs "
        f"`{parity['val_pearson_r_opt']:.5f}` (`Δ = {parity['val_pearson_r_diff']:.6f}`)"
    )
    lines.append(f"- **Val RMSE diff:** `{parity['val_rmse_diff']:.6f}`")
    lines.append(f"- **Final epoch train loss diff:** `{parity['last_train_loss_diff']:.6f}`")
    if parity["ref_5fold_max_pred_diff"] is not None:
        lines.append(
            f"- **5-fold `helixa-k562` max abs prediction diff (771k frags):** "
            f"`{parity['ref_5fold_max_pred_diff']:.2e}`"
        )

    return report, "\n".join(lines) + "\n"


def run_local_ab(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    base_src = Path(args.baseline_src).resolve()
    opt_src = Path(args.optimized_src).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (base_src / "helixa").is_dir():
        raise FileNotFoundError(f"Baseline helixa package not found in {base_src}")
    if not (opt_src / "helixa").is_dir():
        raise FileNotFoundError(f"Optimized helixa package not found in {opt_src}")

    if args.arch_config_json is not None:
        arch_dict = json.loads(Path(args.arch_config_json).read_text(encoding="utf-8"))
    else:
        arch_dict = {"seq_len": int(args.seq_len)}
        # Fill full official HelixaArchConfig defaults from opt_src
        sys.path.insert(0, str(opt_src))
        from helixa.config import HelixaArchConfig

        arch_dict = HelixaArchConfig(seq_len=int(args.seq_len)).model_dump()

    csr_dir: Path | None = Path(args.csr_dir).resolve() if args.csr_dir else None
    bench_bed_path: Path | None = None
    bench_ref_fasta: Path | None = None

    if args.bed_dir is not None:
        if args.reference_fasta is None:
            raise ValueError("--reference-fasta is required with --bed-dir.")
        bench_ref_fasta = Path(args.reference_fasta).resolve()
        cache_dir = (
            Path(args.cache_csr_dir).resolve()
            if args.cache_csr_dir is not None
            else (out_dir / "csr_cache")
        )
        fold0_bed = _prepare_csr_cache_from_beds(
            opt_src,
            Path(args.bed_dir).resolve(),
            bench_ref_fasta,
            cache_dir,
            n_total_folds=args.n_total_folds,
            fold_prefix=args.fold_prefix,
            test_split=args.test_split,
            target_col=args.target_col,
            seq_len=int(arch_dict["seq_len"]),
            max_rows=args.max_rows,
        )
        csr_dir = cache_dir
        if not args.skip_bed_bench:
            bench_bed_path = fold0_bed
    elif csr_dir is None and args.train_tsv is None:
        raise ValueError("Provide --csr-dir, --bed-dir (+ --reference-fasta), or --train-tsv.")

    ref_dir = (
        Path(args.reference_helixa_dir).resolve()
        if (args.reference_helixa_dir is not None and not args.no_reference_helixa)
        else None
    )

    train_splits = [f"{args.fold_prefix}{k}" for k in range(args.n_total_folds) if k != args.fold]
    val_split = f"{args.fold_prefix}{args.fold}"

    base_cfg = {
        "arm": "baseline_main",
        "out_dir": str(out_dir / "arm_baseline"),
        "csr_dir": str(csr_dir) if csr_dir else None,
        "train_splits": train_splits,
        "val_split": val_split,
        "test_split": args.test_split,
        "train_tsv": str(Path(args.train_tsv).resolve()) if args.train_tsv else None,
        "test_tsv": str(Path(args.test_tsv).resolve()) if args.test_tsv else None,
        "bench_bed_path": str(bench_bed_path) if bench_bed_path else None,
        "bench_ref_fasta": str(bench_ref_fasta) if bench_ref_fasta else None,
        "n_total_folds": int(args.n_total_folds),
        "fold": int(args.fold),
        "seed": int(args.seed),
        "target_col": args.target_col,
        "seq_col": args.seq_col,
        "feat_col": args.feat_col,
        "sense_col": args.sense_col,
        "feat_type_col": args.feat_type_col,
        "max_rows": args.max_rows,
        "device": args.device,
        "arch": arch_dict,
        "train_cfg": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "bn_resync_batches": int(args.bn_resync_batches),
            "final_bn_batches": int(args.final_bn_batches),
            "num_workers": int(args.num_workers),
            "seed": int(args.seed),
            "cell_type": args.cell_type,
            "log_interval_sec": float(args.log_interval_sec),
        },
        "reference_helixa_dir": str(ref_dir) if ref_dir else None,
        "bootstrap_resamples": int(args.bootstrap_resamples),
    }
    opt_cfg = {**base_cfg, "arm": "optimized_branch", "out_dir": str(out_dir / "arm_optimized")}

    base_cfg_p = out_dir / "cfg_baseline.json"
    opt_cfg_p = out_dir / "cfg_optimized.json"
    base_cfg_p.write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")
    opt_cfg_p.write_text(json.dumps(opt_cfg, indent=2), encoding="utf-8")

    order = [("base", base_src, base_cfg_p), ("opt", opt_src, opt_cfg_p)]
    if args.order == "opt-first":
        order.reverse()

    arm_results: dict[str, dict[str, Any]] = {}
    for key, src_p, cfg_p in order:
        arm_results[key] = _run_arm_subprocess(src_p, cfg_p)

    # Compare 5-fold ref predictions if both arms produced them
    ref_pred_diff: float | None = None
    bp_f = out_dir / "arm_baseline" / "ref_5fold_preds.npy"
    op_f = out_dir / "arm_optimized" / "ref_5fold_preds.npy"
    if bp_f.exists() and op_f.exists():
        import numpy as np

        ref_pred_diff = float(np.max(np.abs(np.load(bp_f) - np.load(op_f))))

    prev_l4 = None if args.no_l4_attribution else float(args.prev_l4_epoch_sec)
    report, md_text = build_ab_report(
        arm_results["base"],
        arm_results["opt"],
        fold=int(args.fold),
        epochs=int(args.epochs),
        prev_l4_epoch_sec=prev_l4,
        ref_pred_diff=ref_pred_diff,
    )
    (out_dir / "ab_speedup_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "ab_speedup_report.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    return 0, report


# ---------------------------------------------------------------------------
# Google Colab A/B orchestrator (reuses run_k562_benchmark_colab.py primitives)
# ---------------------------------------------------------------------------


def _load_colab_helpers() -> Any:
    helper_path = Path(__file__).resolve().parent / "run_k562_benchmark_colab.py"
    spec = importlib.util.spec_from_file_location("_colab_helpers", helper_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def package_ab_tarball(
    base_src: Path,
    opt_src: Path,
    script_path: Path,
    dest_tar_gz: Path,
    reference_helixa_dir: Path | None = None,
) -> dict[str, Any]:
    """Pack BOTH ``main/src`` and ``perf/speedup-review/src`` into one tarball for Colab."""

    def _skip(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(tarinfo.name).parts
        if any(p in {"__pycache__", ".git", ".mypy_cache", ".pytest_cache"} for p in parts):
            return None
        if tarinfo.name.endswith((".pyc", ".pyo")):
            return None
        return tarinfo

    included = ["main_src", "opt_src", "benchmark_fold_ab.py"]
    with tarfile.open(dest_tar_gz, "w:gz", compresslevel=1) as tf:
        tf.add(base_src, arcname="main_src", filter=_skip)
        tf.add(opt_src, arcname="opt_src", filter=_skip)
        tf.add(script_path, arcname="benchmark_fold_ab.py", filter=_skip)
        if reference_helixa_dir is not None and (reference_helixa_dir / "config.json").exists():
            tf.add(reference_helixa_dir, arcname="hf_release/helixa-k562", filter=_skip)
            included.append("hf_release/helixa-k562")
    return {"size_bytes": dest_tar_gz.stat().st_size, "included": included}


def run_colab_ab(args: argparse.Namespace) -> int:
    ch = _load_colab_helpers()
    base_src = Path(args.baseline_src).resolve()
    opt_src = Path(args.optimized_src).resolve()
    local_out = Path(args.output_dir).resolve()
    local_out.mkdir(parents=True, exist_ok=True)
    ref_dir = (
        Path(args.reference_helixa_dir).resolve()
        if (args.reference_helixa_dir is not None and not args.no_reference_helixa)
        else None
    )
    has_ref = bool(ref_dir is not None and (ref_dir / "config.json").exists())

    remote_root = "/content/helixa_ab"
    remote_out = "/content/helixa_ab_out"
    remote_data = "/content/k562_data/gse301246"

    remote_cmd = [
        "python3",
        "-u",
        f"{remote_root}/benchmark_fold_ab.py",
        "--baseline-src",
        f"{remote_root}/main_src",
        "--optimized-src",
        f"{remote_root}/opt_src",
        "--output-dir",
        remote_out,
        "--fold",
        str(args.fold),
        "--n-total-folds",
        str(args.n_total_folds),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--bn-resync-batches",
        str(args.bn_resync_batches),
        "--final-bn-batches",
        str(args.final_bn_batches),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
        "--seq-len",
        str(args.seq_len),
        "--device",
        "cuda",
        "--order",
        args.order,
        "--bootstrap-resamples",
        str(args.bootstrap_resamples),
        "--cache-csr-dir",
        "/content/k562_ab_csr",
    ]
    if args.download_gse301246:
        remote_cmd.extend(
            ["--bed-dir", remote_data, "--reference-fasta", f"{remote_data}/hg19.fa.gz"]
        )
    elif args.remote_csr_dir:
        remote_cmd.extend(["--csr-dir", str(args.remote_csr_dir)])
    elif args.remote_bed_dir and args.remote_reference_fasta:
        remote_cmd.extend(
            [
                "--bed-dir",
                str(args.remote_bed_dir),
                "--reference-fasta",
                str(args.remote_reference_fasta),
            ]
        )
    else:
        raise ValueError(
            "In --colab mode, pass --download-gse301246, --remote-csr-dir, "
            "or --remote-bed-dir + --remote-reference-fasta."
        )
    if args.max_rows is not None:
        remote_cmd.extend(["--max-rows", str(args.max_rows)])
    if args.skip_bed_bench:
        remote_cmd.append("--skip-bed-bench")
    if has_ref:
        remote_cmd.extend(["--reference-helixa-dir", f"{remote_root}/hf_release/helixa-k562"])
    else:
        remote_cmd.append("--no-reference-helixa")

    cli = ch.ColabClient(
        auth=args.auth,
        colab_sif=args.colab_sif,
        use_apptainer=not args.no_apptainer,
        budget_script=args.budget_script,
        colab_config=args.colab_config,
        state_dir=args.state_dir,
    )

    if args.dry_run:
        print("=== COLAB A/B DRY RUN (no VM allocated) ===")
        print(f"  Apptainer SIF:    {cli.colab_sif or '(direct PATH colab)'}")
        print(f"  Session / GPU:    -s {args.session} --gpu {args.gpu} (high_mem={args.high_mem})")
        print(f"  Retries:          INFINITE every {args.retry_interval_sec:.0f}s (Ctrl+C to stop)")
        print(f"  Baseline src:     {base_src}")
        print(f"  Optimized src:    {opt_src}")
        print(f"  Output dir:       {local_out}")
        print(f"  Remote command:   {shlex.join(remote_cmd)}")
        return 0

    who = cli.run_colab(["whoami"], timeout=60.0)
    if who.returncode != 0:
        raise RuntimeError(f"Colab auth check failed:\n{who.stdout}\n{who.stderr}")
    print(who.stdout.strip(), flush=True)
    st_res = cli.run_budget(["status"], timeout=60.0)
    if st_res is not None and st_res.stdout.strip():
        print(st_res.stdout.strip(), flush=True)

    stop_event = threading.Event()

    def _on_sig(signum: int, _frame: Any) -> None:
        stop_event.set()
        print(f"\n[{_utc_now()}] Signal {signum} received: stopping and cleaning up...", flush=True)

    prev_int, prev_term = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    session_active = False
    try:
        # Acquire requested GPU (fixed 30s infinite retry until found or Ctrl+C)
        attempt = 0
        new_args = ["new", "-s", args.session, "--gpu", args.gpu]
        if args.high_mem:
            new_args.append("--high-mem")
        while not stop_event.is_set():
            attempt += 1
            print(
                f"[{_utc_now()}] [acquire #{attempt}] Requesting Colab {args.gpu} "
                f"session '{args.session}' (Ctrl+C to cancel)...",
                flush=True,
            )
            try:
                res = cli.run_colab(
                    new_args, timeout=180.0, extra_env={"COLAB_CLI_ASSIGN_RETRIES": "1"}
                )
                combined = f"{res.stdout}\n{res.stderr}".strip()
            except subprocess.TimeoutExpired:
                cli.stop_session(args.session)
                ch._interruptible_wait(args.retry_interval_sec, stop_event, attempt)
                continue
            if stop_event.is_set():
                cli.stop_session(args.session)
                raise KeyboardInterrupt
            if res.returncode != 0:
                if ch.is_fatal_auth_error(combined):
                    raise RuntimeError(f"Fatal Colab auth error:\n{combined}")
                cli.stop_session(args.session)
                ch._interruptible_wait(args.retry_interval_sec, stop_event, attempt)
                continue
            gpu_line = ch.verify_session_gpu(cli, args.session, timeout_sec=120.0)
            if gpu_line is None or args.gpu.upper() not in gpu_line.upper():
                print(
                    f"[{_utc_now()}] [acquire #{attempt}] Attached '{gpu_line}' != "
                    f"{args.gpu}; retrying...",
                    flush=True,
                )
                cli.stop_session(args.session)
                ch._interruptible_wait(args.retry_interval_sec, stop_event, attempt)
                continue
            print(f"[{_utc_now()}] Acquired verified GPU: {gpu_line}", flush=True)
            log_flags = ["log-start", "--session", args.session, "--gpu", args.gpu]
            if args.high_mem:
                log_flags.append("--high-mem")
            cli.run_budget(log_flags, timeout=45.0)
            session_active = True
            break

        if not session_active:
            return 130

        # Upload both main/src and opt/src + deps
        with tempfile.TemporaryDirectory(prefix="helixa_ab_pkg_") as tmp_s:
            tar_p = Path(tmp_s) / "helixa_ab.tar.gz"
            info = package_ab_tarball(
                base_src, opt_src, Path(__file__).resolve(), tar_p, ref_dir if has_ref else None
            )
            print(
                f"[{_utc_now()}] Uploading dual-arm package "
                f"({info['size_bytes'] / (1024 * 1024):.2f} MB)...",
                flush=True,
            )
            ch.upload_file_resilient(cli, args.session, tar_p, "/content/helixa_ab.tar.gz")

        setup_code = (
            "import importlib, pathlib, shutil, subprocess, sys, tarfile\n"
            f"root = pathlib.Path({remote_root!r})\n"
            "if root.exists(): shutil.rmtree(root)\n"
            "root.mkdir(parents=True, exist_ok=True)\n"
            "with tarfile.open('/content/helixa_ab.tar.gz', 'r:gz') as tf: tf.extractall(root)\n"
            "missing = []\n"
            "for mod, pkg in (('pydantic','pydantic>=2.0'),('safetensors','safetensors>=0.4'),"
            "('typer','typer>=0.12'),('rich','rich>=13.0'),('h5py','h5py>=3.10')):\n"
            "    try: importlib.import_module(mod)\n"
            "    except ImportError: missing.append(pkg)\n"
            "if missing:\n"
            "    inst = ['uv','pip','install','--system','-q'] if shutil.which('uv') "
            "else [sys.executable,'-m','pip','install','-q']\n"
            "    subprocess.run(inst + missing, check=True)\n"
            "print('AB_STAGE_OK', flush=True)\n"
        )
        cli_s = args.session
        sres = cli.exec_python(cli_s, setup_code, timeout_flag=300, host_timeout=360.0)
        if sres.returncode != 0 or "AB_STAGE_OK" not in sres.stdout:
            raise RuntimeError(f"Remote setup failed:\n{sres.stdout}\n{sres.stderr}")

        if args.download_gse301246:
            print(f"[{_utc_now()}] Downloading GSE301246 + hg19 directly on Colab...", flush=True)
            dres = cli.exec_python(
                cli_s, ch._GSE301246_DOWNLOAD_SCRIPT, timeout_flag=0, host_timeout=1800.0
            )
            if dres.returncode != 0 or "GSE_DOWNLOAD_OK" not in dres.stdout:
                raise RuntimeError(f"GSE301246 download failed:\n{dres.stdout}\n{dres.stderr}")

        # Run A/B benchmark via in-VM heartbeat runner + --timeout 0
        runner_txt = (
            ch._REMOTE_RUNNER_TEMPLATE.replace("__CMD_JSON__", json.dumps(remote_cmd))
            .replace("__OUT_DIR_JSON__", json.dumps(remote_out))
            .replace("__PGID_FILE_JSON__", json.dumps(f"{remote_out}/runner.pgid"))
            .replace("__HEARTBEAT_SEC__", str(float(args.heartbeat_sec)))
            .replace("__TOTAL_FOLDS__", "2")
        )
        rc, _, _ = ch.execute_remote_with_upkeep(
            cli,
            args.session,
            runner_txt,
            local_out,
            high_mem=args.high_mem,
            wall_deadline=time.monotonic() + float(args.wall_timeout_sec),
            probe_interval_sec=float(args.probe_interval_sec),
            stop_below_ccu=float(args.stop_below_ccu),
            stop_event=stop_event,
            gpu=args.gpu,
        )

        # Download report files directly via Contents API
        for fname in ("ab_speedup_report.md", "ab_speedup_report.json", "train.log"):
            cli.run_colab(
                ["download", "-s", args.session, f"{remote_out}/{fname}", str(local_out / fname)],
                timeout=180.0,
            )
        return int(rc)
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        if session_active:
            print(f"[{_utc_now()}] Stopping Colab session '{args.session}'...", flush=True)
            cli.stop_session(args.session)
            out_s = cli.budget_log_stop(args.session).strip()
            if out_s:
                print(out_s, flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    wt_root = _default_worktree_root()
    main_root = _default_main_root(wt_root)
    default_ref = _default_ref_helixa_dir(wt_root)

    parser = argparse.ArgumentParser(
        description=(
            "Controlled same-GPU single-fold A/B speedup benchmark: "
            "main vs perf/speedup-review."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--baseline-src", type=Path, default=main_root / "src")
    parser.add_argument("--optimized-src", type=Path, default=wt_root / "src")
    parser.add_argument("--output-dir", type=Path, required=True)

    # Data inputs
    parser.add_argument("--csr-dir", type=Path, default=None)
    parser.add_argument("--bed-dir", type=Path, default=None)
    parser.add_argument("--reference-fasta", type=Path, default=None)
    parser.add_argument("--cache-csr-dir", type=Path, default=None)
    parser.add_argument("--train-tsv", type=Path, default=None)
    parser.add_argument("--test-tsv", type=Path, default=None)
    parser.add_argument("--skip-bed-bench", action="store_true")
    parser.add_argument("--fold-prefix", type=str, default="fold")
    parser.add_argument("--test-split", type=str, default="test")
    parser.add_argument("--target-col", type=str, default="Log2RPM_K562")
    parser.add_argument("--seq-col", type=str, default="sequence")
    parser.add_argument("--feat-col", type=str, default="FEAT")
    parser.add_argument("--sense-col", type=str, default="FEATsense")
    parser.add_argument("--feat-type-col", type=str, default="FEATtype")
    parser.add_argument("--max-rows", type=int, default=None)

    # Training & eval knobs (default: Fold 0, 2 epochs = ep1 warmup + ep2 steady-state)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-total-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--bn-resync-batches", type=int, default=32)
    parser.add_argument("--final-bn-batches", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-len", type=int, default=600)
    parser.add_argument("--cell-type", type=str, default="K562")
    parser.add_argument("--log-interval-sec", type=float, default=30.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--arch-config-json", type=Path, default=None)
    parser.add_argument("--reference-helixa-dir", type=Path, default=default_ref)
    parser.add_argument("--no-reference-helixa", action="store_true")
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    parser.add_argument("--order", choices=("base-first", "opt-first"), default="base-first")
    parser.add_argument("--prev-l4-epoch-sec", type=float, default=1168.0)
    parser.add_argument("--no-l4-attribution", action="store_true")

    # Optional Google Colab runner flags
    c_grp = parser.add_argument_group("Google Colab execution (--colab)")
    c_grp.add_argument(
        "--colab", action="store_true", help="Run this A/B benchmark on Google Colab."
    )
    c_grp.add_argument("--gpu", choices=("A100", "L4", "T4", "G4", "H100"), default="A100")
    c_grp.add_argument("--high-mem", action="store_true")
    c_grp.add_argument("--session", type=str, default="helixa-fold-ab-a100")
    c_grp.add_argument("--auth", choices=("adc", "oauth2"), default="adc")
    c_grp.add_argument("--download-gse301246", action="store_true")
    c_grp.add_argument("--remote-csr-dir", type=str, default=None)
    c_grp.add_argument("--remote-bed-dir", type=str, default=None)
    c_grp.add_argument("--remote-reference-fasta", type=str, default=None)
    c_grp.add_argument("--retry-interval-sec", type=float, default=30.0)
    c_grp.add_argument("--wall-timeout-sec", type=float, default=14_400.0)
    c_grp.add_argument("--heartbeat-sec", type=float, default=45.0)
    c_grp.add_argument("--probe-interval-sec", type=float, default=300.0)
    c_grp.add_argument("--stop-below-ccu", type=float, default=20.0)
    c_grp.add_argument("--colab-sif", type=Path, default=None)
    c_grp.add_argument("--no-apptainer", action="store_true")
    c_grp.add_argument("--budget-script", type=Path, default=None)
    c_grp.add_argument("--colab-config", type=Path, default=None)
    c_grp.add_argument("--state-dir", type=Path, default=None)
    c_grp.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.colab:
        return run_colab_ab(args)
    rc, _ = run_local_ab(args)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
