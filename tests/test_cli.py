"""End-to-end Typer CLI tests covering every Helixa subcommand."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from typer.testing import CliRunner

from helixa.cli import app
from helixa.config import FoldMetadata, HelixaArchConfig, HelixaEnsembleConfig
from helixa.encoding import write_fasta
from helixa.model import HelixaEnsemble, HelixaModel, HelixaNet, count_parameters

runner = CliRunner()


def _create_mini_bundle(bundle_dir: Path) -> Path:
    arch = HelixaArchConfig(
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
    torch.manual_seed(0)
    net = HelixaNet(arch).eval()
    fm = FoldMetadata(
        fold=0, filename="fold0.safetensors", y_mean=2.0, y_std=1.0, cal_a=1.0, cal_b=0.0
    )
    ens = HelixaEnsemble(
        models=[HelixaModel(net=net, metadata=fm, device=torch.device("cpu"))],
        config=HelixaEnsembleConfig(
            cell_type="K562",
            n_params=count_parameters(net),
            arch=arch,
            folds=[fm],
        ),
    )
    ens.save_pretrained(bundle_dir)
    return bundle_dir


def test_cli_models_and_check_cuda() -> None:
    res_models = runner.invoke(app, ["models"])
    assert res_models.exit_code == 0, res_models.output
    assert "k562" in res_models.output
    assert "allthingsgenome/helixa-k562" in res_models.output

    res_cuda = runner.invoke(app, ["train", "--check-cuda"])
    assert res_cuda.exit_code == 0, res_cuda.output
    assert "PyTorch" in res_cuda.output


def test_cli_predict_variants_mutagenesis_plot_evaluate_and_export(tmp_path: Path) -> None:
    bundle = _create_mini_bundle(tmp_path / "mini_model")

    # 1) predict on FASTA
    fa = tmp_path / "input.fa"
    write_fasta(
        [
            ("CXCR4_chr2:136875708:136875939:-", "ACACACACTATAAAAGACACACACGGGGCGGGGCACAC"),
            ("PROM2", "GCTAGCTAGCCAAGATGGCGCTAGCTAGCTTATCTCTA"),
        ],
        fa,
    )
    pred_out = tmp_path / "preds.tsv"
    res = runner.invoke(
        app,
        [
            "predict",
            "--input",
            str(fa),
            "--output",
            str(pred_out),
            "--model",
            str(bundle),
            "--device",
            "cpu",
            "--include-std",
        ],
    )
    assert res.exit_code == 0, res.output
    assert pred_out.exists()
    df_p = pd.read_csv(pred_out, sep="\t")
    assert len(df_p) == 2 and "prediction_K562" in df_p.columns

    # 2) predict --predict-test-fold & evaluate
    test_tsv = tmp_path / "test.tsv"
    pd.DataFrame(
        {
            "sequence": ["ACGT" * 20, "GCGC" * 20, "TATA" * 20, "CCGG" * 20],
            "activity": [1.0, 2.0, 3.0, 4.0],
        }
    ).to_csv(test_tsv, sep="\t", index=False)

    ptf_out = tmp_path / "ptf_eval"
    res_ptf = runner.invoke(
        app,
        [
            "predict",
            "--input",
            str(test_tsv),
            "--output",
            str(ptf_out),
            "--model",
            str(bundle),
            "--device",
            "cpu",
            "--predict-test-fold",
        ],
    )
    assert res_ptf.exit_code == 0, res_ptf.output
    assert (ptf_out / "eval_metrics.json").exists()

    eval_out = tmp_path / "eval_cmd"
    res_eval = runner.invoke(
        app,
        [
            "evaluate",
            "--input",
            str(test_tsv),
            "--output",
            str(eval_out),
            "--model",
            str(bundle),
            "--device",
            "cpu",
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    assert (eval_out / "eval_metrics.json").exists()

    # 3) score-variants
    var_tsv = tmp_path / "vars.tsv"
    pd.DataFrame(
        {
            "id": ["v1"],
            "ref_seq": ["ACGT" * 20],
            "alt_seq": ["CCGT" + "ACGT" * 19],
        }
    ).to_csv(var_tsv, sep="\t", index=False)
    var_out = tmp_path / "scored.tsv"
    res_var = runner.invoke(
        app,
        [
            "score-variants",
            "--input",
            str(var_tsv),
            "--output",
            str(var_out),
            "--model",
            str(bundle),
            "--device",
            "cpu",
        ],
    )
    assert res_var.exit_code == 0, res_var.output
    assert var_out.exists()
    df_v = pd.read_csv(var_out, sep="\t")
    assert "delta_activity" in df_v.columns

    # 4) mutagenesis + plot
    ism_out = tmp_path / "ism"
    res_ism = runner.invoke(
        app,
        [
            "mutagenesis",
            "--input",
            str(fa),
            "--output",
            str(ism_out),
            "--model",
            str(bundle),
            "--device",
            "cpu",
            "--batch-size",
            "32",
            "--min-effect",
            "0.0",
            "--plot",
        ],
    )
    assert res_ism.exit_code == 0, res_ism.output
    seq_dirs = [p for p in ism_out.iterdir() if p.is_dir()]
    assert len(seq_dirs) == 2

    plot_png = tmp_path / "custom_plot.png"
    res_plot = runner.invoke(
        app,
        [
            "plot",
            "--input",
            str(seq_dirs[0]),
            "--output",
            str(plot_png),
        ],
    )
    assert res_plot.exit_code == 0, res_plot.output
    assert plot_png.exists() and plot_png.stat().st_size > 1000

    # 5) export .pt -> safetensors bundle
    pt_path = tmp_path / "fold0.pt"
    ens_loaded = HelixaEnsemble.from_pretrained(bundle, device="cpu")
    torch.save(
        {
            "fold": 0,
            "arch_cfg": ens_loaded.config.arch.model_dump(),
            "state_dict": ens_loaded.models[0].net.state_dict(),
            "y_mean": 2.0,
            "y_std": 1.0,
            "cal_a": 1.0,
            "cal_b": 0.0,
            "best_epoch": 5,
            "val_metrics": {"pearson_r": 0.85},
        },
        pt_path,
    )
    exp_out = tmp_path / "exported_bundle"
    res_exp = runner.invoke(
        app,
        [
            "export",
            "--checkpoints",
            str(pt_path),
            "--output",
            str(exp_out),
            "--cell-type",
            "K562",
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    assert (exp_out / "fold0.safetensors").exists()
    assert (exp_out / "config.json").exists()
    assert (exp_out / "README.md").exists()


def test_cli_train_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    tr_tsv = tmp_path / "tr.tsv"
    va_tsv = tmp_path / "va.tsv"
    for p, n in ((tr_tsv, 16), (va_tsv, 8)):
        seqs = ["".join(rng.choice(list("ACGT"), size=60)) for _ in range(n)]
        pd.DataFrame({"sequence": seqs, "activity": rng.normal(2.0, 0.8, size=n)}).to_csv(
            p, sep="\t", index=False
        )

    out_dir = tmp_path / "trained"
    res = runner.invoke(
        app,
        [
            "train",
            "--train",
            str(tr_tsv),
            "--val",
            str(va_tsv),
            "--output",
            str(out_dir),
            "--cell-type",
            "CustomLine",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--num-workers",
            "0",
            "--seq-len",
            "128",
            "--device",
            "cpu",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "fold0.safetensors").exists()
    assert (out_dir / "config.json").exists()

    # --folds 1 without --val executes 90/10 single-fold split
    out_split = tmp_path / "trained_90_10"
    res_split = runner.invoke(
        app,
        [
            "train",
            "--train",
            str(tr_tsv),
            "--output",
            str(out_split),
            "--folds",
            "1",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--num-workers",
            "0",
            "--seq-len",
            "128",
            "--device",
            "cpu",
        ],
    )
    assert res_split.exit_code == 0, res_split.output
    assert (out_split / "fold0.safetensors").exists()
    assert not (out_split / "fold1.safetensors").exists()


def test_cli_and_package_lazy_imports() -> None:
    import subprocess
    import sys

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    heavy = ("torch", "matplotlib", "pandas", "scipy", "h5py", "huggingface_hub")

    # 1) Importing helixa and helixa.cli must not load heavy scientific stacks
    code_lazy = (
        "import sys, helixa, helixa.cli, helixa.config; "
        f"loaded = [m for m in {heavy!r} if m in sys.modules]; "
        "assert not loaded, f'Unexpected eager imports: {loaded}'; "
        "assert helixa.__version__ and helixa.SEQ_LEN == 600; "
        "assert set(helixa.__all__).issubset(set(dir(helixa))); "
        "loaded2 = [m for m in ('torch', 'matplotlib') if m in sys.modules]; "
        "assert not loaded2, f'Unexpected imports after constants: {loaded2}'"
    )
    res1 = subprocess.run(
        [sys.executable, "-c", code_lazy],
        env={"PYTHONPATH": src_dir, "PATH": "", "MPLCONFIGDIR": "/tmp/helixa_mpl_cache"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res1.returncode == 0, res1.stderr

    # 2) Every symbol in helixa.__all__ resolves cleanly and invalid attr raises AttributeError
    code_all = (
        "import helixa\n"
        "for name in helixa.__all__:\n"
        "    assert getattr(helixa, name) is not None\n"
        "try:\n"
        "    getattr(helixa, '_nonexistent_symbol_xyz')\n"
        "    raise AssertionError('Expected AttributeError')\n"
        "except AttributeError:\n"
        "    pass\n"
    )
    res2 = subprocess.run(
        [sys.executable, "-c", code_all],
        env={"PYTHONPATH": src_dir, "PATH": "", "MPLCONFIGDIR": "/tmp/helixa_mpl_cache"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr


def test_cli_models_inspect_dir_and_pt_no_weight_load(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys

    bundle = _create_mini_bundle(tmp_path / "mini_bundle")
    expected_dir_json = HelixaEnsemble.from_pretrained(bundle, device="cpu").config.model_dump_json(
        indent=2
    )

    # Bundle directory --inspect matches exactly AND does not import torch/safetensors
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    code_inspect = (
        "import sys; from typer.testing import CliRunner; from helixa.cli import app; "
        f"r = CliRunner().invoke(app, ['models', '--inspect', {str(bundle)!r}]); "
        "assert r.exit_code == 0, r.output; "
        "assert 'torch' not in sys.modules and 'safetensors' not in sys.modules; "
        "print(r.output, end='')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code_inspect],
        env={"PYTHONPATH": src_dir, "PATH": "", "MPLCONFIGDIR": "/tmp/helixa_mpl_cache"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == json.loads(expected_dir_json)

    # Single .pt file --inspect matches HelixaEnsemble.from_pretrained(pt) config bit-for-bit
    ens = HelixaEnsemble.from_pretrained(bundle, device="cpu")
    pt_path = tmp_path / "fold0.pt"
    torch.save(
        {
            "fold": 0,
            "cell_type": "K562",
            "arch_cfg": ens.config.arch.model_dump(),
            "state_dict": ens.models[0].net.state_dict(),
            "y_mean": 2.0,
            "y_std": 1.0,
            "cal_a": 1.0,
            "cal_b": 0.0,
            "best_epoch": 4,
            "val_metrics": {"pearson_r": 0.88},
        },
        pt_path,
    )
    expected_pt_json = HelixaEnsemble.from_pretrained(pt_path, device="cpu").config.model_dump_json(
        indent=2
    )
    res_pt = runner.invoke(app, ["models", "--inspect", str(pt_path)])
    assert res_pt.exit_code == 0, res_pt.output
    assert json.loads(res_pt.output) == json.loads(expected_pt_json)


def test_benchmark_script_gse_parity_flags_and_validation(tmp_path: Path) -> None:
    import argparse
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_speedups.py"
    spec = importlib.util.spec_from_file_location("benchmark_speedups", script_path)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    src_dir = Path(__file__).resolve().parents[1] / "src"
    bundle = _create_mini_bundle(tmp_path / "mini_bundle")

    # Passing --gse-test-bed without --gse-ref-fasta must raise ValueError (never silent no-op)
    bad_args = argparse.Namespace(
        gse_test_bed=str(tmp_path / "fake.bed"),
        gse_ref_fasta=None,
        gse_ism_tsv=None,
        gse_motif_tsv=None,
        gse_synth_tsv=None,
    )
    with pytest.raises(ValueError, match="gse-ref-fasta"):
        bench._run_gse_parity(src_dir, src_dir, bundle, bad_args)

    # All three TSV flags must execute real parity checks and return zero failures
    tsv_paths: dict[str, Path] = {}
    for name in ("ism", "motif", "synth"):
        p = tmp_path / f"{name}.tsv"
        p.write_text(
            "sequence\tLog2RPM_K562\n"
            + "\n".join(
                f"{'ACGT' * (15 + i)}\t{0.5 + 0.3 * i:.3f}" for i in range(6)
            )
            + "\n",
            encoding="utf-8",
        )
        tsv_paths[name] = p

    ok_args = argparse.Namespace(
        gse_test_bed=None,
        gse_ref_fasta=None,
        gse_ism_tsv=str(tsv_paths["ism"]),
        gse_motif_tsv=str(tsv_paths["motif"]),
        gse_synth_tsv=str(tsv_paths["synth"]),
    )
    gse_failures = bench._run_gse_parity(src_dir, src_dir, bundle, ok_args)
    assert isinstance(gse_failures, list)
    assert gse_failures == []
