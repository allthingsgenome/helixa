"""Tests for scripts/benchmark_k562_training.py (full K562 training & PARM benchmark)."""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from helixa.config import HelixaArchConfig
from helixa.model import HelixaEnsemble


def _load_bench_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_k562_training.py"
    spec = importlib.util.spec_from_file_location("benchmark_k562_training", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_arch_dict() -> dict[str, Any]:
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
    ).model_dump()


def _write_synth_bed_gz(path: Path, n: int, seed: int, chrom_len: int) -> None:
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, chrom_len - 80, size=n)
    lens = rng.integers(40, 80, size=n)
    ends = starts + lens
    rows = []
    for i in range(n):
        strand = "+" if i % 2 == 0 else "-"
        feat = f"PROM_{i % 6}"
        sense = "True" if i % 2 == 0 else "False"
        ftype = 0 if i % 3 != 0 else 1
        y = float(rng.normal(2.5, 0.8))
        rows.append(f"chr1\t{starts[i]}\t{ends[i]}\t{strand}\t{y:.4f}\t{feat}\t{sense}\t{ftype}\n")
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("chr\tstart\tend\tstrand\tLog2RPM_K562\tFEAT\tFEATsense\tFEATtype\n")
        fh.writelines(rows)


def test_k562_benchmark_gates_pass_and_fail_conditions() -> None:
    bench = _load_bench_module()
    pub5 = bench.PUBLISHED_TEST_BENCHMARKS["helixa_k562_5fold"]
    pub0 = bench.PUBLISHED_TEST_BENCHMARKS["helixa_k562_fold0"]
    parm5 = bench.PUBLISHED_TEST_BENCHMARKS["pretrained_parm_5fold"]

    # 1) Published 5-fold Helixa K562 metrics must pass every PARM & Helixa gate
    good_report: dict[str, Any] = {
        "trained_folds": [0, 1, 2, 3, 4],
        "fold_summaries": [
            {"fold": k, "val_metrics": bench.PUBLISHED_HELIXA_K562_VAL_FOLDS[k]} for k in range(5)
        ],
        "test_metrics": {
            "fragment_all": {
                "pearson_r": pub5["frag_r"],
                "spearman_r": pub5["frag_rho"],
                "rmse": pub5["frag_rmse"],
                "r2": pub5["frag_r2"],
            },
            "feature_all": {"pearson_r": pub5["feat_r"]},
            "promoter_sense": {"pearson_r": pub5["prom_sense_r"]},
        },
        "per_fold_test_metrics": {
            "0": {
                "fragment_all": {
                    "pearson_r": pub0["frag_r"],
                    "rmse": pub0["frag_rmse"],
                }
            }
        },
        "reference_helixa_live_test_metrics": {
            "fragment_all": {"pearson_r": pub5["frag_r"]},
        },
    }
    gates_ok = bench.evaluate_parm_and_helixa_gates(good_report)
    assert len(gates_ok) == 8
    assert all(g["passed"] for g in gates_ok), gates_ok

    # 2) Pretrained PARM 5-fold metrics must FAIL PARM superiority & Helixa parity gates
    parm_report = {
        **good_report,
        "test_metrics": {
            "fragment_all": {
                "pearson_r": parm5["frag_r"],
                "spearman_r": parm5["frag_rho"],
                "rmse": parm5["frag_rmse"],
                "r2": parm5["frag_r2"],
            },
            "feature_all": {"pearson_r": parm5["feat_r"]},
            "promoter_sense": {"pearson_r": parm5["prom_sense_r"]},
        },
    }
    gates_parm = {g["gate"]: g["passed"] for g in bench.evaluate_parm_and_helixa_gates(parm_report)}
    assert not gates_parm["beats_pretrained_parm_frag_r"]
    assert not gates_parm["beats_pretrained_parm_frag_rmse"]
    assert not gates_parm["beats_pretrained_parm_feat_r"]
    assert not gates_parm["beats_pretrained_parm_promoter_sense_r"]
    assert not gates_parm["matches_published_helixa_5fold_frag_r"]

    # 3) Model beating Pretrained PARM (0.850 > 0.83557) but regressing below Published Helixa
    regressed_report = {
        **good_report,
        "test_metrics": {
            "fragment_all": {"pearson_r": 0.85000, "rmse": 1.00000, "r2": 0.72},
            "feature_all": {"pearson_r": 0.90000},
            "promoter_sense": {"pearson_r": 0.93000},
        },
        "per_fold_test_metrics": {"0": {"fragment_all": {"pearson_r": 0.85000}}},
    }
    gates_reg = {
        g["gate"]: g["passed"] for g in bench.evaluate_parm_and_helixa_gates(regressed_report)
    }
    assert gates_reg["beats_pretrained_parm_frag_r"]
    assert gates_reg["beats_pretrained_parm_frag_rmse"]
    assert not gates_reg["matches_published_helixa_5fold_frag_r"]
    assert not gates_reg["fold0_compares_cleanroom_parm_frag_r"]


def test_k562_benchmark_bed_cache_resume_eval_bootstrap_and_extra_suites(tmp_path: Path) -> None:
    bench = _load_bench_module()
    rng = np.random.default_rng(123)
    alpha = np.array(list("ACGT"))
    chrom_len = 2500
    ref_fa = tmp_path / "hg19_mini.fa"
    ref_fa.write_text(
        ">chr1\n" + "".join(rng.choice(alpha, size=chrom_len)) + "\n", encoding="utf-8"
    )

    bed_dir = tmp_path / "beds"
    bed_dir.mkdir()
    _write_synth_bed_gz(bed_dir / "GSE301246_v2_MH4_fold0.bed.gz", 18, 1, chrom_len)
    _write_synth_bed_gz(bed_dir / "GSE301246_v2_MH4_fold1.bed.gz", 18, 2, chrom_len)
    _write_synth_bed_gz(bed_dir / "GSE301246_v2_MH4_test.bed.gz", 24, 3, chrom_len)

    arch_json = tmp_path / "tiny_arch.json"
    arch_json.write_text(json.dumps(_tiny_arch_dict()), encoding="utf-8")

    cache_dir = tmp_path / "csr_cache"
    out_dir = tmp_path / "run_out"

    # Run 1: BED + FASTA -> caches CSR -> trains fold 0 only
    parser = bench.build_arg_parser()
    args1 = parser.parse_args(
        [
            "--output-dir",
            str(out_dir),
            "--bed-dir",
            str(bed_dir),
            "--reference-fasta",
            str(ref_fa),
            "--cache-csr-dir",
            str(cache_dir),
            "--n-total-folds",
            "2",
            "--folds",
            "0",
            "--epochs",
            "1",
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
            "--skip-gates",
        ]
    )
    rc1, rep1 = bench.run_benchmark(args1)
    assert rc1 == 0
    assert rep1["trained_folds"] == [0]
    assert (cache_dir / "fold0_seq.npy").exists()
    assert (cache_dir / "fold1_seq.npy").exists()
    assert (cache_dir / "test_seq.npy").exists()
    assert (out_dir / "folds" / "fold0" / "config.json").exists()

    # Build optional downstream TSVs + external PARM prediction array
    ism_tsv = tmp_path / "ism.tsv"
    pd.DataFrame(
        {
            "promoter": ["CXCR4"] * 5 + ["LDLR"] * 5,
            "sequence": ["".join(rng.choice(alpha, size=60)) for _ in range(10)],
            "Log2RPM_K562": np.linspace(0.5, 3.0, 10),
        }
    ).to_csv(ism_tsv, sep="\t", index=False)

    motif_tsv = tmp_path / "motif.tsv"
    pd.DataFrame(
        {
            "promoter": ["P1"] * 4 + ["P2"] * 4,
            "motif": ["SP1"] * 4 + ["YY1"] * 4,
            "sequence": ["".join(rng.choice(alpha, size=60)) for _ in range(8)],
            "Log2RPM_K562": np.linspace(-1.0, 2.5, 8),
        }
    ).to_csv(motif_tsv, sep="\t", index=False)

    synth_tsv = tmp_path / "synth.tsv"
    synth_y = [0.5, 1.2, 1.8, 2.4, -np.inf, 0.7, 1.5, np.inf]
    pd.DataFrame(
        {
            "sequence": (
                ["".join(rng.choice(alpha, size=70)) for _ in range(4)]
                + ["".join(rng.choice(alpha, size=120)) for _ in range(4)]
            ),
            "Log2RPM_K562": synth_y,
        }
    ).to_csv(synth_tsv, sep="\t", index=False)

    parm_npy = tmp_path / "parm_preds.npy"
    np.save(parm_npy, rng.normal(2.5, 0.5, size=24))

    # Run 2: Resume from CSR cache across folds 0 & 1 + live ref bootstrap + PARM bootstrap + suites
    args2 = parser.parse_args(
        [
            "--output-dir",
            str(out_dir),
            "--csr-dir",
            str(cache_dir),
            "--n-total-folds",
            "2",
            "--folds",
            "0",
            "1",
            "--resume",
            "--epochs",
            "1",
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
            "--reference-helixa-dir",
            str(out_dir / "folds" / "fold0"),
            "--parm-preds",
            str(parm_npy),
            "--bootstrap-resamples",
            "100",
            "--gse-ism-tsv",
            str(ism_tsv),
            "--gse-motif-tsv",
            str(motif_tsv),
            "--gse-synth-tsv",
            str(synth_tsv),
            "--skip-gates",
        ]
    )
    rc2, rep2 = bench.run_benchmark(args2)
    assert rc2 == 0
    assert rep2["trained_folds"] == [0, 1]
    assert rep2["fold_summaries"][0]["resumed"] is True
    assert rep2["fold_summaries"][1]["resumed"] is False

    # Unified HF ensemble loads both folds cleanly
    ens = HelixaEnsemble.from_pretrained(out_dir, device="cpu")
    assert ens.fold_ids == [0, 1]

    # Full test evaluation & bootstrap outputs present
    tm = rep2["test_metrics"]
    for key in ("fragment_all", "fragment_sense", "fragment_antisense", "feature_all"):
        assert key in tm
    assert set(rep2["per_fold_test_metrics"].keys()) == {"0", "1"}
    assert "fragment_bootstrap" in rep2["bootstrap_vs_reference_helixa"]
    assert "feature_bootstrap" in rep2["bootstrap_vs_reference_helixa"]
    assert "fragment_bootstrap" in rep2["bootstrap_vs_parm"]
    assert "feature_bootstrap" in rep2["bootstrap_vs_parm"]

    # Extra GSE suites ran (including ±inf Spearman handling on synthetic promoters)
    extra = rep2["extra_gse_suites"]
    assert extra["ism"]["n_promoters"] == 2
    assert extra["motif_insertion"]["n_profiles"] == 2
    assert extra["synthetic_promoters"]["all_spearman_r"] is not None
    assert extra["synthetic_promoters"]["long_spearman_r"] is not None
    assert (out_dir / "benchmark_report.md").exists()
    assert (out_dir / "benchmark_report.json").exists()
    assert (out_dir / "test_eval" / "predictions.tsv.gz").exists()

    # Run 3: --eval-only regenerates report cleanly without training
    args3 = parser.parse_args(
        [
            "--output-dir",
            str(out_dir),
            "--csr-dir",
            str(cache_dir),
            "--eval-only",
            "--eval-batch-size",
            "8",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--no-reference-helixa",
            "--skip-gates",
        ]
    )
    rc3, rep3 = bench.run_benchmark(args3)
    assert rc3 == 0
    assert rep3["test_metrics"]["fragment_all"] == rep2["test_metrics"]["fragment_all"]


def test_k562_benchmark_subprocess_imports_worktree_src(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "benchmark_k562_training.py"
    rng = np.random.default_rng(77)
    alpha = np.array(list("ACGT"))

    tr_tsv = tmp_path / "train.tsv"
    pd.DataFrame(
        {
            "sequence": ["".join(rng.choice(alpha, size=60)) for _ in range(24)],
            "Log2RPM_K562": rng.normal(2.0, 0.7, size=24),
            "FEAT": [f"G{i % 6}" for i in range(24)],
        }
    ).to_csv(tr_tsv, sep="\t", index=False)

    te_tsv = tmp_path / "test.tsv"
    pd.DataFrame(
        {
            "sequence": ["".join(rng.choice(alpha, size=60)) for _ in range(12)],
            "Log2RPM_K562": rng.normal(2.0, 0.7, size=12),
            "FEAT": [f"TG{i % 4}" for i in range(12)],
        }
    ).to_csv(te_tsv, sep="\t", index=False)

    arch_json = tmp_path / "tiny.json"
    arch_json.write_text(json.dumps(_tiny_arch_dict()), encoding="utf-8")
    out_dir = tmp_path / "subproc_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--output-dir",
            str(out_dir),
            "--train-tsv",
            str(tr_tsv),
            "--test-tsv",
            str(te_tsv),
            "--n-total-folds",
            "2",
            "--folds",
            "0",
            "--epochs",
            "1",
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
            "--skip-gates",
        ],
        env={"PATH": "", "MPLCONFIGDIR": "/tmp/helixa_mpl_cache"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    rep = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert str(repo_root / "src" / "helixa") in rep["meta"]["helixa_file"]
