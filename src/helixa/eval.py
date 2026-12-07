"""Evaluation metrics, clustered paired bootstrap, and held-out test-fold evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

from helixa.data import BatchedCSRFragmentDataset, CSRDatasetBundle
from helixa.encoding import ONEHOT_TABLE_CPU, codes_to_onehot
from helixa.model import HelixaEnsemble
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
    yt = yt[mask]
    yp = yp[mask]
    if len(yt) == 0:
        return {
            "n": 0.0,
            "pearson_r": 0.0,
            "spearman_r": 0.0,
            "rmse": 0.0,
            "r2": 0.0,
            "cal_slope": 0.0,
        }
    r = _safe_pearson(yt, yp)
    rho = _safe_spearman(yt, yp)
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = float(1.0 - np.sum((yt - yp) ** 2) / ss_tot) if ss_tot > 0.0 else 0.0
    slope = float(np.polyfit(yp, yt, 1)[0]) if float(np.std(yp)) > 1e-12 else 0.0
    return {
        "n": float(len(yt)),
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
    for st in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - st)
        idx = rng.integers(0, k, size=(m, k))
        n_b = cnt[idx].sum(axis=1)
        y1 = sy[idx].sum(axis=1)
        y2 = sy2[idx].sum(axis=1)
        ra = _r_from_sums(
            n_b, y1, y2, sa[idx].sum(axis=1), sa2[idx].sum(axis=1), sya[idx].sum(axis=1)
        )
        rb = _r_from_sums(
            n_b, y1, y2, sb[idx].sum(axis=1), sb2[idx].sum(axis=1), syb[idx].sum(axis=1)
        )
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


@torch.no_grad()
def predict_csr_ensemble(
    ensemble: HelixaEnsemble,
    bundle: CSRDatasetBundle,
    batch_size: int = 1024,
    num_workers: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict calibrated ensemble mean and per-fold predictions over a ``CSRDatasetBundle``."""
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
    )
    dev = ensemble.device
    loader = DataLoader(
        ds, batch_size=None, num_workers=num_workers, pin_memory=(dev.type == "cuda")
    )
    table = ONEHOT_TABLE_CPU.to(dev)
    per_fold_parts: list[list[np.ndarray]] = [[] for _ in ensemble.models]

    for codes_cpu, _ in loader:
        x = codes_to_onehot(codes_cpu.to(dev, non_blocking=True), table)
        for m_idx, model in enumerate(ensemble.models):
            model.net.eval()
            if model.use_amp and dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=model.amp_dtype, enabled=True):
                    raw = model.net(x)
            else:
                raw = model.net(x)
            cal = model.calibrate(raw.float().cpu().numpy())
            per_fold_parts[m_idx].append(cal)

    fold_preds = np.stack(
        [
            np.concatenate(parts, axis=0) if parts else np.empty(0, dtype=np.float64)
            for parts in per_fold_parts
        ],
        axis=0,
    )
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
    pred_df.to_csv(out_dir / "predictions.tsv.gz", sep="\t", index=False, compression="gzip")

    plot_validation_scatter(
        y_true,
        y_pred,
        metrics["fragment_all"],
        f"Helixa ({ensemble.cell_type}) — Fragment-Level Test Evaluation",
        out_dir / "fragment_scatter.png",
    )

    if test_data.feat_ids is not None:
        agg = (
            pd.DataFrame({"feat_id": test_data.feat_ids, "y_true": y_true, "y_pred": y_pred})
            .groupby("feat_id", as_index=False)
            .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean"), n_frags=("y_true", "size"))
        )
        metrics["feature_all"] = compute_regression_metrics(
            agg["y_true"].to_numpy(), agg["y_pred"].to_numpy()
        )
        plot_validation_scatter(
            agg["y_true"].to_numpy(),
            agg["y_pred"].to_numpy(),
            metrics["feature_all"],
            f"Helixa ({ensemble.cell_type}) — Feature-Aggregated Test Evaluation",
            out_dir / "feature_scatter.png",
        )

        if test_data.sense is not None and test_data.feat_type is not None:
            prom_mask = (test_data.sense == 1) & (test_data.feat_type == 0)
            if np.any(prom_mask):
                p_agg = (
                    pd.DataFrame(
                        {
                            "feat_id": test_data.feat_ids[prom_mask],
                            "y_true": y_true[prom_mask],
                            "y_pred": y_pred[prom_mask],
                        }
                    )
                    .groupby("feat_id", as_index=False)
                    .agg(
                        y_true=("y_true", "mean"),
                        y_pred=("y_pred", "mean"),
                        n_frags=("y_true", "size"),
                    )
                )
                p5 = p_agg[p_agg["n_frags"] >= 5]
                chosen = p5 if len(p5) >= 2 else p_agg
                min_frags = 5 if len(p5) >= 2 else 1
                pm = compute_regression_metrics(
                    chosen["y_true"].to_numpy(), chosen["y_pred"].to_numpy()
                )
                pm["min_frags_per_promoter"] = float(min_frags)
                metrics["promoter_sense"] = pm

    (out_dir / "eval_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics
