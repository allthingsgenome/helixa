"""Tests for Helixa single-fold & K-fold training across 4 formats and test-fold evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from helixa.config import HelixaArchConfig
from helixa.data import (
    load_bed_fasta_dataset,
    load_csr_dir,
    load_parm_hdf5,
    load_tsv_dataset,
)
from helixa.encoding import write_fasta
from helixa.eval import (
    compute_regression_metrics,
    evaluate_test_fold,
    paired_cluster_bootstrap_pearson,
)
from helixa.model import HelixaEnsemble
from helixa.train import TrainConfig, train_kfold, train_single_fold


def _tiny_arch() -> HelixaArchConfig:
    return HelixaArchConfig(
        seq_len=128,
        stem_branch_channels=8,
        stage1_channels=16,
        stage2_channels=16,
        stage3_channels=16,
        stage1_blocks=1,
        stage2_blocks=1,
        stage3_blocks=1,
        readout_queries=2,
        readout_cross_dim=16,
        readout_out_per_query=8,
        head_hidden=16,
        ffn_hidden=32,
    )


def _synth_tsv(path: Path, n: int = 24, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    seqs = ["".join(rng.choice(bases, size=80)) for _ in range(n)]
    # Give slight signal correlated with GC count
    ys = [float((s.count("G") + s.count("C")) / len(s) * 4.0 + rng.normal(0, 0.2)) for s in seqs]
    feats = [f"F{i % 4}" for i in range(n)]
    sense = [True if i % 2 == 0 else False for i in range(n)]
    ftype = [0] * n
    pd.DataFrame(
        {
            "sequence": seqs,
            "activity": ys,
            "FEAT": feats,
            "FEATsense": sense,
            "FEATtype": ftype,
        }
    ).to_csv(path, sep="\t", index=False)
    return path


def test_train_single_fold_smoke_all_four_formats(tmp_path: Path) -> None:
    arch = _tiny_arch()
    tcfg = TrainConfig(
        epochs=1,
        batch_size=8,
        eval_batch_size=8,
        num_workers=0,
        bn_resync_batches=2,
        final_bn_batches=2,
        cell_type="K562",
        seed=7,
    )

    # 1) TSV format
    tr_tsv = _synth_tsv(tmp_path / "tr.tsv", n=24, seed=1)
    va_tsv = _synth_tsv(tmp_path / "va.tsv", n=12, seed=2)
    tr_b = load_tsv_dataset(tr_tsv, seq_len=arch.seq_len, feat_col="FEAT", sense_col="FEATsense")
    va_b = load_tsv_dataset(va_tsv, seq_len=arch.seq_len, feat_col="FEAT", sense_col="FEATsense")

    out_tsv = tmp_path / "run_tsv"
    summary = train_single_fold(
        tr_b, va_b, out_tsv, fold=0, arch_cfg=arch, train_cfg=tcfg, device="cpu"
    )
    assert (out_tsv / "fold0.safetensors").exists()
    assert (out_tsv / "config.json").exists()
    assert (out_tsv / "checksums.sha256").exists()
    assert (out_tsv / "history.json").exists()
    assert (out_tsv / "performance_stats" / "loss_per_epoch.png").exists()
    assert (out_tsv / "performance_stats" / "validation_scatter.png").exists()
    assert summary["best_epoch"] == 1

    ens = HelixaEnsemble.from_pretrained(out_tsv, device="cpu")
    preds = ens.predict(["ACGT" * 20, "GCGC" * 20], batch_size=2)
    assert preds.shape == (2,) and np.all(np.isfinite(preds))

    # 2) BED + FASTA format
    ref_fa = tmp_path / "ref.fa"
    rng = np.random.default_rng(3)
    write_fasta([("chr1", "".join(rng.choice(list("ACGT"), size=600)))], ref_fa)
    bed_p = tmp_path / "train.bed"
    pd.DataFrame(
        {
            "chr": ["chr1"] * 12,
            "start": [i * 30 for i in range(12)],
            "end": [i * 30 + 60 for i in range(12)],
            "strand": ["+" if i % 2 == 0 else "-" for i in range(12)],
            "Log2RPM_K562": rng.normal(2.5, 0.8, size=12),
        }
    ).to_csv(bed_p, sep="\t", index=False)
    bed_b = load_bed_fasta_dataset(bed_p, ref_fa, target_col="Log2RPM_K562", seq_len=arch.seq_len)
    train_single_fold(
        bed_b, bed_b, tmp_path / "run_bed", fold=0, arch_cfg=arch, train_cfg=tcfg, device="cpu"
    )
    assert (tmp_path / "run_bed" / "fold0.safetensors").exists()

    # 3) CSR dir format
    csr_dir = tmp_path / "csr"
    csr_dir.mkdir()
    np.save(csr_dir / "fold0_seq.npy", tr_b.seq_concat)
    np.save(csr_dir / "fold0_offsets.npy", tr_b.offsets)
    np.save(csr_dir / "fold0_targets.npy", tr_b.targets)
    csr_b = load_csr_dir(csr_dir, ["fold0"])
    train_single_fold(
        csr_b, va_b, tmp_path / "run_csr", fold=0, arch_cfg=arch, train_cfg=tcfg, device="cpu"
    )
    assert (tmp_path / "run_csr" / "fold0.safetensors").exists()

    # 4) PARM HDF5 format
    h5_p = tmp_path / "parm.hdf5"
    oh = np.zeros((12, 4, 80), dtype=np.float32)
    for i in range(12):
        idx = rng.integers(0, 4, size=60)
        oh[i, idx, np.arange(10, 70)] = 1.0
    with h5py.File(h5_p, "w") as fh:
        fh.create_dataset("X", data=oh)
        fh.create_dataset("K562", data=rng.normal(2.0, 1.0, size=12).astype(np.float32))
    h5_b = load_parm_hdf5([h5_p], cell_type="K562", seq_len=arch.seq_len)
    train_single_fold(
        h5_b, h5_b, tmp_path / "run_h5", fold=0, arch_cfg=arch, train_cfg=tcfg, device="cpu"
    )
    assert (tmp_path / "run_h5" / "fold0.safetensors").exists()


def test_train_kfold_and_evaluate_test_fold(tmp_path: Path) -> None:
    arch = _tiny_arch()
    tcfg = TrainConfig(
        epochs=1,
        batch_size=8,
        eval_batch_size=8,
        num_workers=0,
        bn_resync_batches=2,
        final_bn_batches=2,
        cell_type="HepG2",
        seed=11,
    )
    ds_tsv = _synth_tsv(tmp_path / "full.tsv", n=32, seed=9)
    bundle = load_tsv_dataset(
        ds_tsv,
        seq_len=arch.seq_len,
        feat_col="FEAT",
        sense_col="FEATsense",
        feat_type_col="FEATtype",
    )

    kfold_dir = tmp_path / "kfold_hepg2"
    summary = train_kfold(bundle, kfold_dir, n_folds=2, arch_cfg=arch, train_cfg=tcfg, device="cpu")
    assert len(summary["folds"]) == 2
    assert (kfold_dir / "fold0.safetensors").exists()
    assert (kfold_dir / "fold1.safetensors").exists()

    ens = HelixaEnsemble.from_pretrained(kfold_dir, device="cpu")
    assert ens.cell_type == "HepG2"
    assert ens.fold_ids == [0, 1]

    eval_dir = tmp_path / "eval_out"
    metrics = evaluate_test_fold(ens, bundle, eval_dir, batch_size=8, num_workers=0)
    assert "fragment_all" in metrics
    assert "feature_all" in metrics
    assert "promoter_sense" in metrics
    assert (eval_dir / "eval_metrics.json").exists()
    assert (eval_dir / "predictions.tsv.gz").exists()
    assert (eval_dir / "fragment_scatter.png").exists()
    assert (eval_dir / "feature_scatter.png").exists()

    parsed = json.loads((eval_dir / "eval_metrics.json").read_text(encoding="utf-8"))
    assert parsed["fragment_all"]["n"] == 32


def test_regression_metrics_and_clustered_bootstrap() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(0.0, 2.0, size=200)
    pred_good = y + rng.normal(0.0, 0.3, size=200)
    pred_weak = y + rng.normal(0.0, 1.5, size=200)
    clusters = np.repeat(np.arange(20), 10)

    m = compute_regression_metrics(y, pred_good)
    assert m["pearson_r"] > 0.95
    assert m["r2"] > 0.90

    # Constant prediction edge case must not raise or return NaN
    m_const = compute_regression_metrics(y, np.ones_like(y))
    assert m_const["pearson_r"] == 0.0 and np.isfinite(m_const["rmse"])

    boot = paired_cluster_bootstrap_pearson(
        y, pred_good, pred_weak, clusters, n_resamples=300, seed=42
    )
    assert boot["n_clusters"] == 20
    assert boot["point_delta"] > 0.1
    assert boot["ci_95_low"] > 0.0
    assert boot["p_two_sided"] < 0.05
