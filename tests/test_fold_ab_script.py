"""Tests for scripts/benchmark_fold_ab.py (controlled single-fold A/B speedup benchmark)."""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from helixa.config import HelixaArchConfig


def _load_ab_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_fold_ab.py"
    spec = importlib.util.spec_from_file_location("benchmark_fold_ab", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_bed_gz(path: Path, n: int, seed: int, chrom_len: int) -> None:
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, chrom_len - 80, size=n)
    ends = starts + rng.integers(40, 80, size=n)
    lines = ["chr\tstart\tend\tstrand\tLog2RPM_K562\tFEAT\tFEATsense\tFEATtype\n"]
    for i in range(n):
        strand = "+" if i % 2 == 0 else "-"
        lines.append(
            f"chr1\t{starts[i]}\t{ends[i]}\t{strand}\t{rng.normal(2.0, 0.7):.4f}\t"
            f"F{i % 5}\t{'True' if i % 2 == 0 else 'False'}\t0\n"
        )
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.writelines(lines)


def test_fold_ab_end_to_end_main_vs_optimized_and_report(tmp_path: Path) -> None:
    wt_root = Path(__file__).resolve().parents[1]
    script_path = wt_root / "scripts" / "benchmark_fold_ab.py"
    opt_src = wt_root / "src"
    base_src = (
        wt_root.parents[1] / "src" if wt_root.parent.name == ".worktrees" else opt_src
    )

    rng = np.random.default_rng(11)
    chrom_len = 2500
    ref_fa = tmp_path / "mini.fa"
    ref_fa.write_text(
        ">chr1\n" + "".join(rng.choice(list("ACGT"), size=chrom_len)) + "\n", encoding="utf-8"
    )
    bed_dir = tmp_path / "beds"
    bed_dir.mkdir()
    _write_bed_gz(bed_dir / "GSE301246_v2_MH4_fold0.bed.gz", 16, 1, chrom_len)
    _write_bed_gz(bed_dir / "GSE301246_v2_MH4_fold1.bed.gz", 16, 2, chrom_len)
    _write_bed_gz(bed_dir / "GSE301246_v2_MH4_test.bed.gz", 16, 3, chrom_len)

    arch_json = tmp_path / "tiny_arch.json"
    arch_json.write_text(
        HelixaArchConfig(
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
        ).model_dump_json(),
        encoding="utf-8",
    )

    out_dir = tmp_path / "ab_out"
    res = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--baseline-src",
            str(base_src),
            "--optimized-src",
            str(opt_src),
            "--output-dir",
            str(out_dir),
            "--bed-dir",
            str(bed_dir),
            "--reference-fasta",
            str(ref_fa),
            "--n-total-folds",
            "2",
            "--fold",
            "0",
            "--epochs",
            "2",
            "--batch-size",
            "8",
            "--eval-batch-size",
            "8",
            "--bn-resync-batches",
            "1",
            "--final-bn-batches",
            "1",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--arch-config-json",
            str(arch_json),
            "--no-reference-helixa",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    rep = json.loads((out_dir / "ab_speedup_report.json").read_text(encoding="utf-8"))
    md = (out_dir / "ab_speedup_report.md").read_text(encoding="utf-8")

    # Verify both arms imported their respective source trees and recorded full phase breakdowns
    assert str(base_src) in rep["baseline"]["details"]["helixa_file"]
    assert str(opt_src) in rep["optimized"]["details"]["helixa_file"]
    keys = {c["key"] for c in rep["comparisons"]}
    for expected in (
        "bed_load_fold_sec",
        "ep1_total_sec",
        "steady_train_loop_sec",
        "steady_bn_resync_sec",
        "steady_val_predict_sec",
        "steady_epoch_sec",
        "total_train_single_fold_sec",
        "eval_test_1fold_sec",
    ):
        assert expected in keys
    assert rep["parity"]["last_train_loss_diff"] < 1e-3
    assert "Phase-by-Phase Same-GPU Speedup" in md
    assert "Exact Hardware (A100 vs L4)" in md


def test_fold_ab_colab_dry_run_and_dual_package(tmp_path: Path) -> None:
    wt_root = Path(__file__).resolve().parents[1]
    script_path = wt_root / "scripts" / "benchmark_fold_ab.py"
    mod = _load_ab_module()

    # Dual tarball packs both main_src and opt_src cleanly
    tar_p = tmp_path / "ab.tar.gz"
    info = mod.package_ab_tarball(wt_root / "src", wt_root / "src", script_path, tar_p)
    assert info["size_bytes"] > 1000
    with tarfile.open(tar_p, "r:gz") as tf:
        names = tf.getnames()
    assert "benchmark_fold_ab.py" in names
    assert any(n.startswith("main_src/helixa/") for n in names)
    assert any(n.startswith("opt_src/helixa/") for n in names)

    # --colab --dry-run succeeds without allocating any VM
    res = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--colab",
            "--dry-run",
            "--gpu",
            "A100",
            "--download-gse301246",
            "--epochs",
            "2",
            "--output-dir",
            str(tmp_path / "colab_ab"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "COLAB A/B DRY RUN" in res.stdout
    assert "INFINITE every 30s" in res.stdout
    assert "--baseline-src /content/helixa_ab/main_src" in res.stdout
    assert "--optimized-src /content/helixa_ab/opt_src" in res.stdout
