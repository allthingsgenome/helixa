"""Reproducible single-fold and K-fold training for Helixa models.

Implements the exact GenLab run0034 training recipe:
- Hybrid loss: ``SmoothL1(beta=0.5) + corr_weight * (1 - Pearson)``
- Linear warmup + cosine learning-rate decay with AdamW + gradient clipping
- Exponential Moving Average (EMA) weights + post-epoch / final BatchNorm resync
- Post-training affine calibration on validation predictions
- Safe cross-GPU AMP (bf16 on Ampere/Ada/Hopper, fp16+GradScaler on T4/Volta, fp32 on CPU/MPS)
- Diagnostic epoch curves, validation scatter plots, and Hugging Face safetensors bundle output
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader, Subset

from helixa.config import FoldMetadata, HelixaArchConfig, HelixaEnsembleConfig
from helixa.data import BatchedCSRFragmentDataset, CSRDatasetBundle
from helixa.encoding import ADAPTOR_3P, ADAPTOR_5P, codes_to_onehot, get_onehot_table
from helixa.eval import compute_regression_metrics
from helixa.model import (
    HelixaEnsemble,
    HelixaModel,
    HelixaNet,
    count_parameters,
    resolve_device_and_amp,
)
from helixa.plot import plot_training_curves, plot_validation_scatter


class TrainConfig(BaseModel):
    """Training hyperparameters matching the verified K562 GSE301246 recipe."""

    epochs: int = Field(default=12, ge=1)
    batch_size: int = Field(default=512, ge=1)
    eval_batch_size: int = Field(default=1024, ge=1)
    lr_max: float = Field(default=2e-3, gt=0.0)
    lr_min: float = Field(default=2e-5, gt=0.0)
    weight_decay: float = Field(default=0.02, ge=0.0)
    grad_clip: float = Field(default=2.0, ge=0.0)
    patience: int = Field(default=4, ge=1)
    corr_weight: float = Field(default=0.15, ge=0.0)
    ema_decay_max: float = Field(default=0.998, ge=0.0, lt=1.0)
    bn_resync_batches: int = Field(default=32, ge=0)
    final_bn_batches: int = Field(default=64, ge=0)
    num_workers: int = Field(default=4, ge=0)
    seed: int = Field(default=42)
    cell_type: str = Field(default="custom")
    adaptor_5p: str = Field(default=ADAPTOR_5P)
    adaptor_3p: str = Field(default=ADAPTOR_3P)
    log_interval_sec: float = Field(default=60.0, gt=0.0)


def _hybrid_loss(pred: torch.Tensor, target: torch.Tensor, corr_weight: float) -> torch.Tensor:
    pred_f = pred.float()
    target_f = target.float()
    reg = F.smooth_l1_loss(pred_f, target_f, beta=0.5)
    if corr_weight <= 0.0 or pred_f.numel() < 4:
        return reg
    pc = pred_f - pred_f.mean()
    tc = target_f - target_f.mean()
    denom = torch.sqrt((pc * pc).sum() * (tc * tc).sum() + 1e-8)
    corr = (pc * tc).sum() / denom
    return reg + corr_weight * (1.0 - corr)


def _fit_affine_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    slope_min: float = 0.90,
    slope_max: float = 1.25,
) -> tuple[float, float]:
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    var = float(np.var(yp))
    if not math.isfinite(var) or var < 1e-10:
        return 1.0, 0.0
    cov = float(np.mean((yp - yp.mean()) * (yt - yt.mean())))
    slope = float(np.clip(cov / var, slope_min, slope_max))
    intercept = float(yt.mean() - slope * yp.mean())
    if not (math.isfinite(slope) and math.isfinite(intercept)):
        return 1.0, 0.0
    return slope, intercept


@torch.no_grad()
def _resync_bn(
    model: nn.Module,
    bundle: CSRDatasetBundle,
    y_fit: np.ndarray,
    batch_size: int,
    n_batches: int,
    seq_len: int,
    device: torch.device,
    table: torch.Tensor,
    use_amp: bool,
    amp_dtype: torch.dtype,
    seed: int,
    subset_indices: np.ndarray | None = None,
    num_workers: int = 0,
) -> None:
    n_items = int(subset_indices.shape[0]) if subset_indices is not None else len(bundle)
    if n_batches <= 0 or n_items == 0:
        return
    ds = BatchedCSRFragmentDataset(
        bundle.seq_concat,
        bundle.offsets,
        y_fit,
        batch_size=batch_size,
        random_pad=True,
        shuffle=True,
        seed=seed,
        seq_len=seq_len,
        drop_last=False,
        return_targets=False,
        subset_indices=subset_indices,
    )
    n_take = min(n_batches, len(ds))
    model.train()
    is_cuda = device.type == "cuda"
    if is_cuda and num_workers > 0:
        resync_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
            Subset(ds, range(n_take)),
            batch_size=None,
            num_workers=num_workers,
            pin_memory=True,
        )
        for codes_cpu, _ in resync_loader:
            if codes_cpu.shape[0] < 2:
                continue
            x = codes_to_onehot(codes_cpu.to(device, non_blocking=True), table)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    _ = model(x)
            else:
                _ = model(x)
    else:
        for b_idx in range(n_take):
            codes_cpu, _ = ds[b_idx]
            if codes_cpu.shape[0] < 2:
                continue
            if is_cuda:
                codes_cpu = codes_cpu.pin_memory()
            x = codes_to_onehot(codes_cpu.to(device, non_blocking=True), table)
            if use_amp and is_cuda:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    _ = model(x)
            else:
                _ = model(x)
    model.eval()


@torch.inference_mode()
def _predict_raw_csr(
    model: nn.Module,
    bundle: CSRDatasetBundle,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    table: torch.Tensor,
    use_amp: bool,
    amp_dtype: torch.dtype,
    num_workers: int,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None,
    n_samples: int | None = None,
    subset_indices: np.ndarray | None = None,
) -> np.ndarray:
    model.eval()
    total = (
        n_samples
        if n_samples is not None
        else (int(subset_indices.shape[0]) if subset_indices is not None else len(bundle))
    )
    if total == 0:
        return np.empty(0, dtype=np.float64)

    eff_loader = loader
    if eff_loader is None:
        ds = BatchedCSRFragmentDataset(
            bundle.seq_concat,
            bundle.offsets,
            bundle.targets,
            batch_size=batch_size,
            random_pad=False,
            shuffle=False,
            seed=0,
            seq_len=seq_len,
            drop_last=False,
            return_targets=False,
            subset_indices=subset_indices,
        )
        eff_loader = DataLoader(
            ds, batch_size=None, num_workers=num_workers, pin_memory=(device.type == "cuda")
        )

    out_all = np.empty(total, dtype=np.float64)
    pos = 0
    is_cuda = device.type == "cuda"
    for codes_cpu, _ in eff_loader:
        bsz = int(codes_cpu.shape[0])
        x = codes_to_onehot(codes_cpu.to(device, non_blocking=True), table)
        if use_amp and is_cuda:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                out = model(x)
        else:
            out = model(x)
        out_all[pos : pos + bsz] = out.float().cpu().numpy()
        pos += bsz
    return out_all


def _loss_accum_dtype(device: torch.device) -> torch.dtype:
    """Select on-device loss accumulation dtype (Apple Silicon MPS lacks float64)."""
    return torch.float32 if device.type == "mps" else torch.float64


def _train_fold_core(
    train_data: CSRDatasetBundle,
    val_data: CSRDatasetBundle,
    fold: int,
    arch_cfg: HelixaArchConfig,
    train_cfg: TrainConfig,
    device: str = "auto",
    train_indices: np.ndarray | None = None,
    val_indices: np.ndarray | None = None,
) -> tuple[HelixaModel, dict[str, Any], np.ndarray]:
    """Train one fold and return the calibrated ``HelixaModel``, summary, and val predictions."""
    t_start = time.perf_counter()
    eff_seed = int(train_cfg.seed + fold * 100)
    torch.manual_seed(eff_seed)
    np.random.seed(eff_seed)

    dev, use_amp, amp_dtype = resolve_device_and_amp(device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(eff_seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    table = get_onehot_table(dev)
    use_grad_scaler = use_amp and dev.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    tr_targets = (
        train_data.targets[train_indices] if train_indices is not None else train_data.targets
    )
    va_targets = val_data.targets[val_indices] if val_indices is not None else val_data.targets
    tr_y_raw = tr_targets.astype(np.float64)
    va_y_raw = va_targets.astype(np.float64)
    y_mean = float(np.mean(tr_y_raw))
    y_std = max(float(np.std(tr_y_raw)), 1e-6)
    tr_y_fit = ((tr_y_raw - y_mean) / y_std).astype(np.float32)

    model = HelixaNet(arch_cfg).to(dev)
    ema_model = copy.deepcopy(model).to(dev)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_params = tuple(ema_model.parameters())
    live_params = tuple(model.parameters())

    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr_max, weight_decay=train_cfg.weight_decay
    )
    steps_per_epoch = max(1, math.ceil(len(tr_y_fit) / train_cfg.batch_size))
    total_steps = max(1, steps_per_epoch * train_cfg.epochs)
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 10))

    def _set_lr(step: int) -> float:
        if step < warmup_steps:
            lr = train_cfg.lr_max * float(step + 1) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            lr = train_cfg.lr_min + 0.5 * (train_cfg.lr_max - train_cfg.lr_min) * (
                1.0 + math.cos(math.pi * min(1.0, prog))
            )
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        return lr

    val_ds = BatchedCSRFragmentDataset(
        val_data.seq_concat,
        val_data.offsets,
        va_targets,
        batch_size=train_cfg.eval_batch_size,
        random_pad=False,
        shuffle=False,
        seed=0,
        seq_len=arch_cfg.seq_len,
        drop_last=False,
        return_targets=False,
        subset_indices=val_indices,
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        val_ds,
        batch_size=None,
        num_workers=train_cfg.num_workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(train_cfg.num_workers > 0),
    )

    best_val_r = -2.0
    best_state = {
        k: v.detach().to(device="cpu", copy=True) for k, v in ema_model.state_dict().items()
    }
    best_epoch = 1
    stale = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    loss_accum_dtype = _loss_accum_dtype(dev)
    loss_accum = torch.zeros((), dtype=loss_accum_dtype, device=dev)

    try:
        for epoch in range(1, train_cfg.epochs + 1):
            ep_t0 = time.perf_counter()
            tr_ds = BatchedCSRFragmentDataset(
                train_data.seq_concat,
                train_data.offsets,
                tr_y_fit,
                batch_size=train_cfg.batch_size,
                random_pad=True,
                shuffle=True,
                seed=eff_seed + epoch * 997,
                seq_len=arch_cfg.seq_len,
                drop_last=False,
                subset_indices=train_indices,
            )
            tr_loader = DataLoader(
                tr_ds,
                batch_size=None,
                num_workers=train_cfg.num_workers,
                pin_memory=(dev.type == "cuda"),
            )

            model.train()
            loss_accum.zero_()
            n_seen = 0
            last_lr = train_cfg.lr_max
            last_log_t = ep_t0
            n_batches = len(tr_ds)

            for b_idx, (codes_cpu, y_cpu) in enumerate(tr_loader, start=1):
                if codes_cpu.shape[0] < 2:
                    # BatchNorm1d requires >= 2 samples in training mode
                    continue
                last_lr = _set_lr(global_step)
                x = codes_to_onehot(codes_cpu.to(dev, non_blocking=True), table)
                y_b = y_cpu.to(dev, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                if use_amp and dev.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                        preds = model(x)
                else:
                    preds = model(x)

                loss = _hybrid_loss(preds, y_b, train_cfg.corr_weight)
                if use_grad_scaler:
                    scaler.scale(loss).backward()
                    if train_cfg.grad_clip > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if train_cfg.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                    optimizer.step()
                global_step += 1

                decay = min(
                    train_cfg.ema_decay_max, float(1 + global_step) / float(10 + global_step)
                )
                with torch.no_grad():
                    torch._foreach_mul_(ema_params, decay)
                    torch._foreach_add_(ema_params, live_params, alpha=1.0 - decay)

                bsz = int(y_b.shape[0])
                loss_accum.add_(loss.detach().to(loss_accum_dtype) * float(bsz))
                n_seen += bsz

                now = time.perf_counter()
                if (now - last_log_t >= train_cfg.log_interval_sec) or (b_idx == 1 and epoch == 1):
                    elapsed = max(now - ep_t0, 1e-6)
                    rate = n_seen / elapsed
                    eta_s = max(0.0, (len(tr_y_fit) - n_seen) / max(rate, 1e-6))
                    loss_val = float(loss_accum.item()) / max(1, n_seen)
                    print(
                        f"  [fold {fold} ep {epoch:02d}/{train_cfg.epochs:02d} "
                        f"batch {b_idx}/{n_batches}] loss={loss_val:.4f} "
                        f"rate={rate:,.0f} frag/s eta={eta_s:.0f}s",
                        flush=True,
                    )
                    last_log_t = now

            _resync_bn(
                ema_model,
                train_data,
                tr_y_fit,
                batch_size=train_cfg.eval_batch_size,
                n_batches=train_cfg.bn_resync_batches,
                seq_len=arch_cfg.seq_len,
                device=dev,
                table=table,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                seed=eff_seed + epoch * 31,
                subset_indices=train_indices,
                num_workers=train_cfg.num_workers,
            )
            va_raw = _predict_raw_csr(
                ema_model,
                val_data,
                batch_size=train_cfg.eval_batch_size,
                seq_len=arch_cfg.seq_len,
                device=dev,
                table=table,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                num_workers=train_cfg.num_workers,
                loader=val_loader,
                n_samples=len(va_y_raw),
                subset_indices=val_indices,
            )
            va_uncal = va_raw * y_std + y_mean
            va_m = compute_regression_metrics(va_y_raw, va_uncal)
            ep_dt = time.perf_counter() - ep_t0
            train_loss = float(loss_accum.item()) / max(1, n_seen)

            rec = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_pearson_r": va_m["pearson_r"],
                "val_spearman_r": va_m["spearman_r"],
                "val_rmse": va_m["rmse"],
                "val_r2": va_m["r2"],
                "val_cal_slope": va_m["cal_slope"],
                "lr": round(last_lr, 7),
                "epoch_sec": round(ep_dt, 1),
            }
            history.append(rec)
            print(
                f"[fold {fold} ep {epoch:02d}/{train_cfg.epochs:02d}] "
                f"loss={train_loss:.4f} val_r={va_m['pearson_r']:.5f} "
                f"val_rmse={va_m['rmse']:.4f} lr={last_lr:.2e} ({ep_dt:.1f}s)",
                flush=True,
            )

            if math.isfinite(va_m["pearson_r"]) and va_m["pearson_r"] > best_val_r + 1e-5:
                best_val_r = va_m["pearson_r"]
                best_epoch = epoch
                for k, v in ema_model.state_dict().items():
                    best_state[k].copy_(v.detach())
                stale = 0
            else:
                stale += 1
                if epoch >= 3 and stale >= train_cfg.patience:
                    print(
                        f"[fold {fold}] Early stopping at epoch {epoch} "
                        f"(best={best_epoch}, r={best_val_r:.5f})",
                        flush=True,
                    )
                    break

        ema_model.load_state_dict(best_state, strict=True)
        _resync_bn(
            ema_model,
            train_data,
            tr_y_fit,
            batch_size=train_cfg.eval_batch_size,
            n_batches=train_cfg.final_bn_batches,
            seq_len=arch_cfg.seq_len,
            device=dev,
            table=table,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            seed=eff_seed + 9999,
            subset_indices=train_indices,
            num_workers=train_cfg.num_workers,
        )

        va_raw_best = _predict_raw_csr(
            ema_model,
            val_data,
            batch_size=train_cfg.eval_batch_size,
            seq_len=arch_cfg.seq_len,
            device=dev,
            table=table,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            num_workers=train_cfg.num_workers,
            loader=val_loader,
            n_samples=len(va_y_raw),
            subset_indices=val_indices,
        )
    finally:
        del val_loader

    va_uncal_best = va_raw_best * y_std + y_mean
    cal_a, cal_b = _fit_affine_calibration(va_y_raw, va_uncal_best, 0.90, 1.25)
    va_cal_final = cal_a * va_uncal_best + cal_b
    final_val_m = compute_regression_metrics(va_y_raw, va_cal_final)
    total_sec = time.perf_counter() - t_start

    fm = FoldMetadata(
        fold=fold,
        filename=f"fold{fold}.safetensors",
        y_mean=y_mean,
        y_std=y_std,
        cal_a=cal_a,
        cal_b=cal_b,
        best_epoch=best_epoch,
        val_metrics=final_val_m,
    )
    wrapped = HelixaModel(
        net=ema_model,
        metadata=fm,
        device=dev,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        adaptor_5p=train_cfg.adaptor_5p,
        adaptor_3p=train_cfg.adaptor_3p,
    )
    summary: dict[str, Any] = {
        "fold": fold,
        "cell_type": train_cfg.cell_type,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "y_mean": round(y_mean, 6),
        "y_std": round(y_std, 6),
        "cal_a": round(cal_a, 6),
        "cal_b": round(cal_b, 6),
        "val_metrics": final_val_m,
        "device": str(dev),
        "amp_dtype": str(amp_dtype),
        "total_train_sec": round(total_sec, 1),
        "history": history,
    }
    return wrapped, summary, va_cal_final


def train_single_fold(
    train_data: CSRDatasetBundle,
    val_data: CSRDatasetBundle,
    output_dir: Path | str,
    fold: int = 0,
    arch_cfg: HelixaArchConfig | None = None,
    train_cfg: TrainConfig | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Train a single Helixa fold and save safetensors bundle, history, and diagnostic plots."""
    arch = arch_cfg if arch_cfg is not None else HelixaArchConfig()
    tcfg = train_cfg if train_cfg is not None else TrainConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wrapped, summary, va_preds = _train_fold_core(
        train_data=train_data,
        val_data=val_data,
        fold=fold,
        arch_cfg=arch,
        train_cfg=tcfg,
        device=device,
    )

    ens = HelixaEnsemble(
        models=[wrapped],
        config=HelixaEnsembleConfig(
            cell_type=tcfg.cell_type,
            adaptor_5p=tcfg.adaptor_5p,
            adaptor_3p=tcfg.adaptor_3p,
            n_params=count_parameters(wrapped.net),
            arch=arch,
            folds=[wrapped.metadata],
        ),
    )
    ens.save_pretrained(out_dir)
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    perf_dir = out_dir / "performance_stats"
    perf_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(summary["history"], perf_dir / "loss_per_epoch.png")
    plot_validation_scatter(
        val_data.targets,
        va_preds,
        summary["val_metrics"],
        f"Helixa ({tcfg.cell_type}) Fold {fold} — Validation Scatter",
        perf_dir / "validation_scatter.png",
    )
    return summary


def _assign_kfold_indices(bundle: CSRDatasetBundle, n_folds: int, seed: int) -> np.ndarray:
    """Assign deterministic group-aware folds when ``feat_ids`` exist, else random folds."""
    rng = np.random.default_rng(seed)
    n = len(bundle)
    if bundle.feat_ids is not None:
        unique_feats = np.unique(bundle.feat_ids)
        if len(unique_feats) >= n_folds:
            perm_feats = rng.permutation(unique_feats)
            inv_perm = np.empty(len(unique_feats), dtype=np.int64)
            inv_perm[np.searchsorted(unique_feats, perm_feats)] = (
                np.arange(len(unique_feats), dtype=np.int64) % n_folds
            )
            return np.asarray(
                inv_perm[np.searchsorted(unique_feats, bundle.feat_ids)], dtype=np.int64
            )
    perm = rng.permutation(n)
    fold_ids = np.empty(n, dtype=np.int64)
    fold_ids[perm] = np.arange(n, dtype=np.int64) % n_folds
    return fold_ids


def train_kfold(
    dataset: CSRDatasetBundle,
    output_dir: Path | str,
    n_folds: int = 5,
    fold_assignments: np.ndarray | None = None,
    arch_cfg: HelixaArchConfig | None = None,
    train_cfg: TrainConfig | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Train a multi-fold cross-validation ``HelixaEnsemble`` and save a unified HF bundle."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if len(dataset) < n_folds:
        raise ValueError(
            f"Dataset has only {len(dataset)} samples, which is fewer than n_folds={n_folds}."
        )
    arch = arch_cfg if arch_cfg is not None else HelixaArchConfig()
    tcfg = train_cfg if train_cfg is not None else TrainConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    perf_dir = out_dir / "performance_stats"
    perf_dir.mkdir(parents=True, exist_ok=True)

    folds_arr = (
        np.asarray(fold_assignments, dtype=np.int64)
        if fold_assignments is not None
        else _assign_kfold_indices(dataset, n_folds=n_folds, seed=tcfg.seed)
    )
    if len(folds_arr) != len(dataset):
        raise ValueError(
            f"fold_assignments length ({len(folds_arr)}) != dataset size ({len(dataset)})."
        )

    models: list[HelixaModel] = []
    fold_summaries: list[dict[str, Any]] = []
    for k in range(n_folds):
        val_idx = np.flatnonzero(folds_arr == k)
        tr_idx = np.flatnonzero(folds_arr != k)
        if len(tr_idx) == 0 or len(val_idx) == 0:
            raise ValueError(
                f"Fold {k} produced an empty split (train={len(tr_idx)}, val={len(val_idx)})."
            )

        wrapped, summary, va_preds = _train_fold_core(
            train_data=dataset,
            val_data=dataset,
            fold=k,
            arch_cfg=arch,
            train_cfg=tcfg,
            device=device,
            train_indices=tr_idx,
            val_indices=val_idx,
        )
        models.append(wrapped)
        fold_summaries.append(summary)
        (out_dir / f"history_fold{k}.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        plot_training_curves(summary["history"], perf_dir / f"fold{k}_loss_per_epoch.png")
        plot_validation_scatter(
            dataset.targets[val_idx],
            va_preds,
            summary["val_metrics"],
            f"Helixa ({tcfg.cell_type}) Fold {k} — Validation Scatter",
            perf_dir / f"fold{k}_validation_scatter.png",
        )

    ens = HelixaEnsemble(
        models=models,
        config=HelixaEnsembleConfig(
            cell_type=tcfg.cell_type,
            adaptor_5p=tcfg.adaptor_5p,
            adaptor_3p=tcfg.adaptor_3p,
            n_params=count_parameters(models[0].net),
            arch=arch,
            folds=[m.metadata for m in models],
        ),
    )
    ens.save_pretrained(out_dir)

    overall: dict[str, Any] = {
        "cell_type": tcfg.cell_type,
        "n_folds": n_folds,
        "n_params": count_parameters(models[0].net),
        "mean_val_pearson_r": round(
            float(np.mean([s["val_metrics"]["pearson_r"] for s in fold_summaries])), 5
        ),
        "folds": fold_summaries,
    }
    (out_dir / "kfold_summary.json").write_text(
        json.dumps(overall, indent=2) + "\n", encoding="utf-8"
    )
    return overall
