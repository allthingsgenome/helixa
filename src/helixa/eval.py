"""Evaluation metrics, clustered paired bootstrap, and held-out test-fold evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

from helixa.data import BatchedCSRFragmentDataset, CSRDatasetBundle
from helixa.encoding import codes_to_onehot, get_onehot_table
from helixa.model import HelixaEnsemble, HelixaNet
from helixa.plot import plot_validation_scatter


def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or float(np.std(y_true)) < 1e-12 or float(np.std(y_pred)) < 1e-12:
        return 0.0
    val = float(pearsonr(y_true, y_pred)[0])
    return val if np.isfinite(val) else 0.0


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or float(np.std(y_true)) < 1e-12 or float(np.std(y_pred)) < 1e-12:
        return 0.0
    val = float(spearmanr(y_true, y_pred).statistic)
    return val if np.isfinite(val) else 0.0


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute Pearson r, Spearman rho, RMSE, R^2, and calibration slope on finite pairs."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not bool(np.all(mask)):
        yt = yt[mask]
        yp = yp[mask]
    n = len(yt)
    if n == 0:
        return {
            "n": 0.0,
            "pearson_r": 0.0,
            "spearman_r": 0.0,
            "rmse": 0.0,
            "r2": 0.0,
            "cal_slope": 0.0,
        }

    dyt = yt - float(yt.mean())
    dyp = yp - float(yp.mean())
    err = yt - yp
    ss_tot = float(np.dot(dyt, dyt))
    ss_pred = float(np.dot(dyp, dyp))
    cov_sum = float(np.dot(dyt, dyp))
    sse = float(np.dot(err, err))

    std_yt = math.sqrt(ss_tot / float(n))
    std_yp = math.sqrt(ss_pred / float(n))

    if n >= 2 and std_yt >= 1e-12 and std_yp >= 1e-12:
        r_raw = cov_sum / math.sqrt(ss_tot * ss_pred)
        r = float(min(1.0, max(-1.0, r_raw))) if math.isfinite(r_raw) else 0.0
        rho_raw = float(spearmanr(yt, yp).statistic)
        rho = rho_raw if math.isfinite(rho_raw) else 0.0
    else:
        r = 0.0
        rho = 0.0

    rmse = math.sqrt(sse / float(n))
    r2 = (1.0 - sse / ss_tot) if ss_tot > 0.0 else 0.0
    slope = (cov_sum / ss_pred) if (n >= 2 and std_yp > 1e-12) else 0.0
    return {
        "n": float(n),
        "pearson_r": round(r, 5),
        "spearman_r": round(rho, 5),
        "rmse": round(rmse, 5),
        "r2": round(r2, 5),
        "cal_slope": round(slope, 4),
    }


def paired_cluster_bootstrap_pearson(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    cluster_ids: np.ndarray,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Fast sufficient-statistic clustered paired bootstrap for ``r(A) - r(B)``."""
    yt = np.asarray(y_true, dtype=np.float64)
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    cids = np.asarray(cluster_ids, dtype=np.int64)
    n_clusters = int(cids.max()) + 1

    cnt = np.bincount(cids, minlength=n_clusters).astype(np.float64)
    keep = cnt > 0
    sy = np.bincount(cids, weights=yt, minlength=n_clusters)[keep]
    sy2 = np.bincount(cids, weights=yt * yt, minlength=n_clusters)[keep]
    sa = np.bincount(cids, weights=pa, minlength=n_clusters)[keep]
    sa2 = np.bincount(cids, weights=pa * pa, minlength=n_clusters)[keep]
    sya = np.bincount(cids, weights=yt * pa, minlength=n_clusters)[keep]
    sb = np.bincount(cids, weights=pb, minlength=n_clusters)[keep]
    sb2 = np.bincount(cids, weights=pb * pb, minlength=n_clusters)[keep]
    syb = np.bincount(cids, weights=yt * pb, minlength=n_clusters)[keep]
    cnt = cnt[keep]
    k = int(cnt.shape[0])
    stats = np.ascontiguousarray(
        np.column_stack([cnt, sy, sy2, sa, sa2, sya, sb, sb2, syb]), dtype=np.float64
    )

    def _r_from_sums(
        n_s: np.ndarray,
        y1: np.ndarray,
        y2: np.ndarray,
        p1: np.ndarray,
        p2: np.ndarray,
        yp_s: np.ndarray,
    ) -> np.ndarray:
        cov = yp_s - (y1 * p1) / n_s
        vy = np.maximum(y2 - (y1 * y1) / n_s, 1e-12)
        vp = np.maximum(p2 - (p1 * p1) / n_s, 1e-12)
        return np.asarray(cov / np.sqrt(vy * vp), dtype=np.float64)

    point_delta = _safe_pearson(yt, pa) - _safe_pearson(yt, pb)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=np.float64)
    chunk = 500
    sub_chunk = 50
    for st in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - st)
        idx = rng.integers(0, k, size=(m, k))
        if k > 64:
            for s0 in range(0, m, sub_chunk):
                s1 = min(s0 + sub_chunk, m)
                sub_idx = idx[s0:s1]
                sm = s1 - s0
                row_off = (np.arange(sm, dtype=np.int64) * k)[:, None]
                weights = (
                    np.bincount((sub_idx + row_off).ravel(), minlength=sm * k)
                    .reshape(sm, k)
                    .astype(np.float64)
                )
                sums = weights @ stats
                n_b = sums[:, 0]
                y1 = sums[:, 1]
                y2 = sums[:, 2]
                ra = _r_from_sums(n_b, y1, y2, sums[:, 3], sums[:, 4], sums[:, 5])
                rb = _r_from_sums(n_b, y1, y2, sums[:, 6], sums[:, 7], sums[:, 8])
                deltas[st + s0 : st + s1] = ra - rb
        else:
            sums = stats[idx].sum(axis=1)
            n_b = sums[:, 0]
            y1 = sums[:, 1]
            y2 = sums[:, 2]
            ra = _r_from_sums(n_b, y1, y2, sums[:, 3], sums[:, 4], sums[:, 5])
            rb = _r_from_sums(n_b, y1, y2, sums[:, 6], sums[:, 7], sums[:, 8])
            deltas[st : st + m] = ra - rb

    ci_low, ci_high = np.quantile(deltas, [0.025, 0.975])
    se = float(np.std(deltas, ddof=1)) if n_resamples > 1 else 0.0
    p_two_sided = min(1.0, float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0))))
    return {
        "n_clusters": k,
        "n_resamples": n_resamples,
        "point_delta": round(float(point_delta), 5),
        "se": round(se, 5),
        "ci_95_low": round(float(ci_low), 5),
        "ci_95_high": round(float(ci_high), 5),
        "p_two_sided": round(p_two_sided, 5),
    }


def _aggregate_by_feat_id(
    feat_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sorted-feat_id mean ``y_true``, mean ``y_pred``, and fragment counts via bincount."""
    fids = np.asarray(feat_ids, dtype=np.int64)
    if fids.size == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
        )
    min_id = int(fids.min())
    max_id = int(fids.max())
    if min_id >= 0 and max_id < max(fids.size * 4, 65536):
        counts = np.bincount(fids, minlength=max_id + 1)
        keep = counts > 0
        c_keep = counts[keep]
        yt_mean = np.bincount(fids, weights=y_true, minlength=max_id + 1)[keep] / c_keep
        yp_mean = np.bincount(fids, weights=y_pred, minlength=max_id + 1)[keep] / c_keep
        return yt_mean, yp_mean, c_keep.astype(np.int64, copy=False)

    _, inv = np.unique(fids, return_inverse=True)
    counts = np.bincount(inv)
    yt_mean = np.bincount(inv, weights=y_true) / counts
    yp_mean = np.bincount(inv, weights=y_pred) / counts
    return yt_mean, yp_mean, counts.astype(np.int64, copy=False)


@torch.inference_mode()
def predict_csr_ensemble(
    ensemble: HelixaEnsemble,
    bundle: CSRDatasetBundle,
    batch_size: int = 1024,
    num_workers: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict calibrated ensemble mean and per-fold predictions over a ``CSRDatasetBundle``."""
    k_models = len(ensemble.models)
    n = len(bundle)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty((k_models, 0), dtype=np.float64)

    ds = BatchedCSRFragmentDataset(
        bundle.seq_concat,
        bundle.offsets,
        bundle.targets,
        batch_size=batch_size,
        random_pad=False,
        shuffle=False,
        seed=0,
        seq_len=ensemble.seq_len,
        drop_last=False,
        return_targets=False,
    )
    dev = ensemble.device
    is_cuda = dev.type == "cuda"
    loader = DataLoader(ds, batch_size=None, num_workers=num_workers, pin_memory=is_cuda)
    table = get_onehot_table(dev)

    for model in ensemble.models:
        model.net.eval()

    need_dinuc = any(m.net.use_dinuc_epistasis for m in ensemble.models)
    y_stds = np.array([m.metadata.y_std for m in ensemble.models], dtype=np.float64)[:, None]
    y_means = np.array([m.metadata.y_mean for m in ensemble.models], dtype=np.float64)[:, None]
    cal_as = np.array([m.metadata.cal_a for m in ensemble.models], dtype=np.float64)[:, None]
    cal_bs = np.array([m.metadata.cal_b for m in ensemble.models], dtype=np.float64)[:, None]

    fold_preds = np.empty((k_models, n), dtype=np.float64)
    pos = 0
    for codes_cpu, _ in loader:
        bsz = int(codes_cpu.shape[0])
        x = codes_to_onehot(codes_cpu.to(dev, non_blocking=True), table)
        pre = HelixaNet._precompute_inputs(x, use_dinuc=need_dinuc)
        raw_parts: list[torch.Tensor] = []
        for model in ensemble.models:
            if model.use_amp and is_cuda:
                with torch.amp.autocast("cuda", dtype=model.amp_dtype, enabled=True):
                    raw = model.net._forward_precomputed(x, pre)
            else:
                raw = model.net._forward_precomputed(x, pre)
            raw_parts.append(raw.float())
        raw_batch = torch.stack(raw_parts, dim=0).cpu().numpy().astype(np.float64)
        fold_preds[:, pos : pos + bsz] = cal_as * (raw_batch * y_stds + y_means) + cal_bs
        pos += bsz

    mean_preds = fold_preds.mean(axis=0)
    return mean_preds, fold_preds


def evaluate_test_fold(
    ensemble: HelixaEnsemble,
    test_data: CSRDatasetBundle,
    output_dir: Path | str,
    batch_size: int = 1024,
    num_workers: int = 4,
) -> dict[str, Any]:
    """Evaluate a Helixa ensemble on a held-out test fold (fragment + feature + promoter levels).

    Writes ``eval_metrics.json``, ``predictions.tsv.gz``, ``fragment_scatter.png``,
    and (when feature IDs are present) ``feature_scatter.png``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true = test_data.targets.astype(np.float64)
    y_pred, fold_preds = predict_csr_ensemble(
        ensemble, test_data, batch_size=batch_size, num_workers=num_workers
    )

    metrics: dict[str, Any] = {
        "cell_type": ensemble.cell_type,
        "folds": ensemble.fold_ids,
        "fragment_all": compute_regression_metrics(y_true, y_pred),
    }
    if test_data.sense is not None:
        sense_mask = test_data.sense == 1
        anti_mask = test_data.sense == 0
        if np.any(sense_mask):
            metrics["fragment_sense"] = compute_regression_metrics(
                y_true[sense_mask], y_pred[sense_mask]
            )
        if np.any(anti_mask):
            metrics["fragment_antisense"] = compute_regression_metrics(
                y_true[anti_mask], y_pred[anti_mask]
            )

    pred_df = pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "y_pred_std": (
                fold_preds.std(axis=0, ddof=0) if fold_preds.shape[0] > 1 else np.zeros_like(y_pred)
            ),
        }
    )
    if test_data.feat_ids is not None:
        pred_df["feat_id"] = test_data.feat_ids
    if test_data.sense is not None:
        pred_df["sense"] = test_data.sense
    if test_data.feat_type is not None:
        pred_df["feat_type"] = test_data.feat_type
    pred_df.to_csv(
        out_dir / "predictions.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )

    plot_validation_scatter(
        y_true,
        y_pred,
        metrics["fragment_all"],
        f"Helixa ({ensemble.cell_type}) — Fragment-Level Test Evaluation",
        out_dir / "fragment_scatter.png",
    )

    if test_data.feat_ids is not None:
        agg_yt, agg_yp, _ = _aggregate_by_feat_id(test_data.feat_ids, y_true, y_pred)
        metrics["feature_all"] = compute_regression_metrics(agg_yt, agg_yp)
        plot_validation_scatter(
            agg_yt,
            agg_yp,
            metrics["feature_all"],
            f"Helixa ({ensemble.cell_type}) — Feature-Aggregated Test Evaluation",
            out_dir / "feature_scatter.png",
        )

        if test_data.sense is not None and test_data.feat_type is not None:
            prom_mask = (test_data.sense == 1) & (test_data.feat_type == 0)
            if np.any(prom_mask):
                p_yt, p_yp, p_cnt = _aggregate_by_feat_id(
                    test_data.feat_ids[prom_mask], y_true[prom_mask], y_pred[prom_mask]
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

    (out_dir / "eval_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics
