"""Unified Typer + Rich command-line interface for Helixa."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from helixa.version import __version__

app = typer.Typer(
    name="helixa",
    help=(
        "Helixa — lightweight fragment-native deep learning toolkit for human promoter "
        "activity prediction, variant scoring, in-silico mutagenesis, and custom training."
    ),
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"helixa {__version__}")
        raise typer.Exit()


@app.callback()
def _main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show Helixa version and exit.",
        ),
    ] = False,
) -> None:
    del version


def _parse_folds(folds_str: str | None) -> list[int] | None:
    if not folds_str:
        return None
    return [int(tok.strip()) for tok in folds_str.split(",") if tok.strip()]


def _expand_path_list(items: list[Path] | None) -> list[Path]:
    if not items:
        return []
    out: list[Path] = []
    for item in items:
        raw = str(item)
        if "," in raw:
            out.extend(Path(p.strip()) for p in raw.split(",") if p.strip())
        else:
            out.append(item)
    return out


@app.command()
def predict(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Input FASTA (or test-fold TSV/CSV/BED/CSR/HDF5 with --predict-test-fold).",
        ),
    ],
    output_path: Annotated[
        Path,
        typer.Option(
            "--output", "-o", help="Output TSV file (or output directory for test-fold eval)."
        ),
    ],
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model alias ('k562'), HF repo ID, or local path."),
    ] = "k562",
    folds: Annotated[
        str | None,
        typer.Option("--folds", help="Comma-separated fold indices to average (e.g. '0,1,2')."),
    ] = None,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b")] = 512,
    device: Annotated[str, typer.Option("--device", "-d")] = "auto",
    include_std: Annotated[
        bool,
        typer.Option("--include-std", help="Include ensemble fold std and per-fold columns."),
    ] = False,
    predict_test_fold: Annotated[
        bool,
        typer.Option(
            "--predict-test-fold",
            help="PARM-compatible test-fold evaluation mode (computes metrics & scatter plots).",
        ),
    ] = False,
    fmt: Annotated[
        Literal["auto", "tsv", "csv", "bed", "csr", "hdf5"],
        typer.Option("--format", help="Dataset format when --predict-test-fold is enabled."),
    ] = "auto",
    seq_col: Annotated[str, typer.Option("--seq-col")] = "sequence",
    target_col: Annotated[str, typer.Option("--target-col")] = "activity",
    feat_col: Annotated[str | None, typer.Option("--feat-col")] = None,
    sense_col: Annotated[str | None, typer.Option("--sense-col")] = None,
    feat_type_col: Annotated[str | None, typer.Option("--feat-type-col")] = None,
    reference_fasta: Annotated[Path | None, typer.Option("--reference-fasta")] = None,
    splits: Annotated[
        str | None, typer.Option("--splits", help="CSR split names (comma-separated).")
    ] = None,
    num_workers: Annotated[int, typer.Option("--num-workers")] = 0,
) -> None:
    """Predict promoter activity from FASTA or evaluate a held-out test fold."""
    from helixa.model import HelixaEnsemble

    ens = HelixaEnsemble.from_pretrained(model, folds=_parse_folds(folds), device=device)

    if predict_test_fold:
        from helixa.data import load_dataset
        from helixa.eval import evaluate_test_fold

        split_list = [s.strip() for s in splits.split(",")] if splits else None
        bundle = load_dataset(
            [input_path],
            fmt=fmt,
            seq_col=seq_col,
            target_col=target_col,
            feat_col=feat_col,
            sense_col=sense_col,
            feat_type_col=feat_type_col,
            reference_fasta=reference_fasta,
            split_names=split_list,
            cell_type=ens.cell_type,
            seq_len=ens.seq_len,
        )
        metrics = evaluate_test_fold(
            ens, bundle, output_path, batch_size=batch_size, num_workers=num_workers
        )
        frag = metrics["fragment_all"]
        console.print(
            f"[bold green]Evaluated {int(frag['n']):,} test fragments[/bold green] -> "
            f"r={frag['pearson_r']:.5f}, ρ={frag['spearman_r']:.5f}, RMSE={frag['rmse']:.4f} "
            f"(saved to {output_path})"
        )
        return

    from helixa.predict import predict_fasta

    df = predict_fasta(
        ens,
        fasta_path=input_path,
        output_path=output_path,
        batch_size=batch_size,
        include_fold_std=include_std,
    )
    console.print(
        f"[bold green]Predicted {len(df):,} sequences[/bold green] "
        f"({ens.cell_type}, {len(ens.models)} fold(s)) -> {output_path}"
    )


@app.command("score-variants")
def score_variants_cmd(
    input_path: Annotated[
        Path,
        typer.Option("--input", "-i", help="Variants TSV/CSV or VCF/VCF.gz file."),
    ],
    output_path: Annotated[
        Path, typer.Option("--output", "-o", help="Output scored TSV/CSV path.")
    ],
    model: Annotated[str, typer.Option("--model", "-m")] = "k562",
    folds: Annotated[str | None, typer.Option("--folds")] = None,
    reference_fasta: Annotated[
        Path | None,
        typer.Option("--reference-fasta", "-r", help="Reference genome FASTA (required for VCF)."),
    ] = None,
    window_size: Annotated[int, typer.Option("--window-size")] = 232,
    one_based: Annotated[
        bool,
        typer.Option(
            "--one-based", help="Interpret TSV 'pos' coordinates as 1-based instead of 0-based."
        ),
    ] = False,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b")] = 512,
    device: Annotated[str, typer.Option("--device", "-d")] = "auto",
) -> None:
    """Zero-shot promoter variant effect scoring (alt - ref) from TSV/CSV or VCF."""
    from helixa.model import HelixaEnsemble
    from helixa.predict import score_variants

    ens = HelixaEnsemble.from_pretrained(model, folds=_parse_folds(folds), device=device)
    df = score_variants(
        ens,
        variants_path=input_path,
        output_path=output_path,
        reference_fasta=reference_fasta,
        window_size=window_size,
        one_based=one_based,
        batch_size=batch_size,
    )
    console.print(f"[bold green]Scored {len(df):,} variant alleles[/bold green] -> {output_path}")


@app.command()
def mutagenesis(
    input_path: Annotated[Path, typer.Option("--input", "-i", help="Input promoter FASTA file.")],
    output_dir: Annotated[Path, typer.Option("--output", "-o", help="Output root directory.")],
    model: Annotated[str, typer.Option("--model", "-m")] = "k562",
    folds: Annotated[str | None, typer.Option("--folds")] = None,
    motif_db: Annotated[
        Path | None,
        typer.Option(
            "--motif-db", help="Custom MEME or JASPAR motif file (defaults to bundled core panel)."
        ),
    ] = None,
    no_motifs: Annotated[bool, typer.Option("--no-motifs", help="Skip TF motif scanning.")] = False,
    pwm_threshold: Annotated[float, typer.Option("--pwm-threshold")] = 0.75,
    min_effect: Annotated[float, typer.Option("--min-effect")] = 0.05,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b")] = 512,
    device: Annotated[str, typer.Option("--device", "-d")] = "auto",
    plot_results: Annotated[
        bool,
        typer.Option("--plot", help="Also render publication ISM plot for each sequence."),
    ] = False,
    plot_format: Annotated[Literal["pdf", "png", "svg"], typer.Option("--plot-format")] = "pdf",
    top_motifs: Annotated[int, typer.Option("--top-motifs")] = 8,
) -> None:
    """Run exhaustive single-nucleotide in-silico mutagenesis (ISM) and TF motif scanning."""
    from helixa.ism import run_mutagenesis_fasta
    from helixa.model import HelixaEnsemble
    from helixa.motifs import load_motifs

    ens = HelixaEnsemble.from_pretrained(model, folds=_parse_folds(folds), device=device)
    motifs = None if no_motifs else load_motifs(motif_db)
    results = run_mutagenesis_fasta(
        ens,
        fasta_path=input_path,
        output_dir=output_dir,
        batch_size=batch_size,
        motifs=motifs,
        scan_motifs=not no_motifs,
        pwm_rel_threshold=pwm_threshold,
        min_abs_effect=min_effect,
    )
    if plot_results:
        from helixa.plot import plot_ism

        for res in results:
            seq_dir = output_dir / res.safe_id
            plot_ism(
                res,
                output_path=seq_dir / f"ism_{res.safe_id}.{plot_format}",
                top_k_motifs=top_motifs,
            )
    console.print(
        f"[bold green]Completed ISM for {len(results):,} sequence(s)[/bold green] -> {output_dir}"
    )


@app.command()
def plot(
    input_dir: Annotated[
        Path,
        typer.Option(
            "--input", "-i", help="Per-sequence ISM directory produced by 'helixa mutagenesis'."
        ),
    ],
    output_path: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output figure path (.pdf, .png, or .svg)."),
    ] = None,
    fmt: Annotated[Literal["pdf", "png", "svg"], typer.Option("--format", "-f")] = "pdf",
    top_motifs: Annotated[int, typer.Option("--top-motifs")] = 8,
    dpi: Annotated[int, typer.Option("--dpi")] = 200,
) -> None:
    """Render a 3-panel publication ISM figure from a mutagenesis output directory."""
    from helixa.plot import plot_ism

    saved = plot_ism(input_dir, output_path=output_path, top_k_motifs=top_motifs, dpi=dpi, fmt=fmt)
    console.print(f"[bold green]Saved ISM plot[/bold green] -> {saved}")


@app.command()
def train(
    train_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--train", "-t", help="Training data path(s): TSV/CSV, BED, CSR dir, or HDF5."
        ),
    ] = None,
    val_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--val", "-v", help="Optional validation data path(s) for single-fold training."
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Output directory for safetensors bundle & diagnostics."
        ),
    ] = None,
    fmt: Annotated[
        Literal["auto", "tsv", "csv", "bed", "csr", "hdf5"],
        typer.Option("--format"),
    ] = "auto",
    seq_col: Annotated[str, typer.Option("--seq-col")] = "sequence",
    target_col: Annotated[str, typer.Option("--target-col")] = "activity",
    feat_col: Annotated[str | None, typer.Option("--feat-col")] = None,
    reference_fasta: Annotated[Path | None, typer.Option("--reference-fasta")] = None,
    train_splits: Annotated[str | None, typer.Option("--train-splits")] = None,
    val_splits: Annotated[str | None, typer.Option("--val-splits")] = None,
    cell_type: Annotated[str, typer.Option("--cell-type")] = "custom",
    n_folds: Annotated[
        int,
        typer.Option("--folds", help="Number of CV folds when --val is omitted (1 = 90/10 split)."),
    ] = 5,
    fold: Annotated[int, typer.Option("--fold", help="Fold index for single-fold training.")] = 0,
    epochs: Annotated[int, typer.Option("--epochs")] = 12,
    batch_size: Annotated[int, typer.Option("--batch-size")] = 512,
    eval_batch_size: Annotated[int, typer.Option("--eval-batch-size")] = 1024,
    lr_max: Annotated[float, typer.Option("--lr")] = 2e-3,
    num_workers: Annotated[int, typer.Option("--num-workers")] = 4,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    seq_len: Annotated[int, typer.Option("--seq-len")] = 600,
    device: Annotated[str, typer.Option("--device", "-d")] = "auto",
    check_cuda: Annotated[
        bool,
        typer.Option("--check-cuda", help="Print PyTorch / CUDA / AMP diagnostics and exit."),
    ] = False,
) -> None:
    """Train a single Helixa fold or K-fold ensemble on TSV, CSV, BED+FASTA, CSR, or PARM HDF5."""
    if check_cuda:
        import torch

        from helixa.model import resolve_device_and_amp

        dev, use_amp, amp_dtype = resolve_device_and_amp(device)
        console.print(f"PyTorch version : {torch.__version__}")
        console.print(f"CUDA available  : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            console.print(f"CUDA device     : {torch.cuda.get_device_name(0)}")
            console.print(f"BF16 supported  : {torch.cuda.is_bf16_supported()}")
        console.print(f"Resolved device : {dev} (AMP={use_amp}, dtype={amp_dtype})")
        return

    resolved_train = _expand_path_list(train_paths)
    if not resolved_train or output_dir is None:
        console.print(
            "[bold red]Error:[/bold red] --train and --output are required (unless --check-cuda)."
        )
        raise typer.Exit(code=2)

    import numpy as np

    from helixa.config import HelixaArchConfig
    from helixa.data import load_dataset, subset_bundle
    from helixa.train import TrainConfig, train_kfold, train_single_fold

    arch = HelixaArchConfig(seq_len=seq_len)
    tcfg = TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        lr_max=lr_max,
        num_workers=num_workers,
        seed=seed,
        cell_type=cell_type,
    )

    tr_split_list = [s.strip() for s in train_splits.split(",")] if train_splits else None
    tr_bundle = load_dataset(
        resolved_train,
        fmt=fmt,
        seq_col=seq_col,
        target_col=target_col,
        feat_col=feat_col,
        reference_fasta=reference_fasta,
        split_names=tr_split_list,
        cell_type=cell_type,
        seq_len=seq_len,
    )

    resolved_val = _expand_path_list(val_paths)
    if resolved_val or val_splits:
        va_sources = resolved_val if resolved_val else resolved_train
        va_split_list = [s.strip() for s in val_splits.split(",")] if val_splits else None
        va_bundle = load_dataset(
            va_sources,
            fmt=fmt,
            seq_col=seq_col,
            target_col=target_col,
            feat_col=feat_col,
            reference_fasta=reference_fasta,
            split_names=va_split_list,
            cell_type=cell_type,
            seq_len=seq_len,
        )
        summary = train_single_fold(
            tr_bundle,
            va_bundle,
            output_dir,
            fold=fold,
            arch_cfg=arch,
            train_cfg=tcfg,
            device=device,
        )
        console.print(
            f"[bold green]Trained fold {fold}[/bold green] -> "
            f"val_r={summary['val_metrics']['pearson_r']:.5f}, "
            f"val_rmse={summary['val_metrics']['rmse']:.4f} ({output_dir})"
        )
    elif n_folds == 1:
        n_total = len(tr_bundle)
        if n_total < 2:
            console.print("[bold red]Error:[/bold red] Need at least 2 samples for 90/10 split.")
            raise typer.Exit(code=2)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        n_val = max(1, int(round(n_total * 0.1)))
        if n_val >= n_total:
            n_val = 1
        va_sub = subset_bundle(tr_bundle, perm[:n_val])
        tr_sub = subset_bundle(tr_bundle, perm[n_val:])
        summary = train_single_fold(
            tr_sub, va_sub, output_dir, fold=fold, arch_cfg=arch, train_cfg=tcfg, device=device
        )
        console.print(
            f"[bold green]Trained 90/10 single fold {fold}[/bold green] -> "
            f"val_r={summary['val_metrics']['pearson_r']:.5f}, "
            f"val_rmse={summary['val_metrics']['rmse']:.4f} ({output_dir})"
        )
    else:
        summary = train_kfold(
            tr_bundle,
            output_dir,
            n_folds=n_folds,
            arch_cfg=arch,
            train_cfg=tcfg,
            device=device,
        )
        console.print(
            f"[bold green]Trained {summary['n_folds']}-fold ensemble[/bold green] -> "
            f"mean val_r={summary['mean_val_pearson_r']:.5f} ({output_dir})"
        )


@app.command()
def evaluate(
    input_path: Annotated[Path, typer.Option("--input", "-i", help="Held-out test dataset path.")],
    output_dir: Annotated[
        Path, typer.Option("--output", "-o", help="Output metrics & plots directory.")
    ],
    model: Annotated[str, typer.Option("--model", "-m")] = "k562",
    folds: Annotated[str | None, typer.Option("--folds")] = None,
    fmt: Annotated[
        Literal["auto", "tsv", "csv", "bed", "csr", "hdf5"], typer.Option("--format")
    ] = "auto",
    seq_col: Annotated[str, typer.Option("--seq-col")] = "sequence",
    target_col: Annotated[str, typer.Option("--target-col")] = "activity",
    feat_col: Annotated[str | None, typer.Option("--feat-col")] = None,
    sense_col: Annotated[str | None, typer.Option("--sense-col")] = None,
    feat_type_col: Annotated[str | None, typer.Option("--feat-type-col")] = None,
    reference_fasta: Annotated[Path | None, typer.Option("--reference-fasta")] = None,
    splits: Annotated[str | None, typer.Option("--splits")] = None,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b")] = 1024,
    num_workers: Annotated[int, typer.Option("--num-workers")] = 0,
    device: Annotated[str, typer.Option("--device", "-d")] = "auto",
) -> None:
    """Evaluate a Helixa model/ensemble on a held-out test fold (fragment & feature metrics)."""
    from helixa.data import load_dataset
    from helixa.eval import evaluate_test_fold
    from helixa.model import HelixaEnsemble

    ens = HelixaEnsemble.from_pretrained(model, folds=_parse_folds(folds), device=device)
    split_list = [s.strip() for s in splits.split(",")] if splits else None
    bundle = load_dataset(
        [input_path],
        fmt=fmt,
        seq_col=seq_col,
        target_col=target_col,
        feat_col=feat_col,
        sense_col=sense_col,
        feat_type_col=feat_type_col,
        reference_fasta=reference_fasta,
        split_names=split_list,
        cell_type=ens.cell_type,
        seq_len=ens.seq_len,
    )
    metrics = evaluate_test_fold(
        ens, bundle, output_dir, batch_size=batch_size, num_workers=num_workers
    )
    frag = metrics["fragment_all"]
    console.print(
        f"[bold green]Evaluation complete[/bold green] (n={int(frag['n']):,}): "
        f"r={frag['pearson_r']:.5f}, ρ={frag['spearman_r']:.5f}, RMSE={frag['rmse']:.4f} "
        f"-> {output_dir}"
    )


@app.command("export")
def export_cmd(
    checkpoints: Annotated[
        list[Path],
        typer.Option(
            "--checkpoints",
            "-c",
            help="One or more .pt checkpoint paths (repeat flag or comma-separate).",
        ),
    ],
    output_dir: Annotated[
        Path, typer.Option("--output", "-o", help="Output HF release bundle dir.")
    ],
    cell_type: Annotated[str, typer.Option("--cell-type")] = "K562",
    model_card: Annotated[
        Path | None,
        typer.Option("--model-card", help="Optional custom README.md Model Card path."),
    ] = None,
) -> None:
    """Export trained PyTorch (.pt) checkpoints into a Hugging Face safetensors bundle."""
    from helixa.export import export_checkpoints_to_hf_bundle

    ckpts = _expand_path_list(checkpoints)
    card_text = model_card.read_text(encoding="utf-8") if model_card is not None else None
    out = export_checkpoints_to_hf_bundle(
        ckpts, output_dir, cell_type=cell_type, model_card_text=card_text
    )
    console.print(
        f"[bold green]Exported {len(ckpts)} fold(s) to safetensors bundle[/bold green] -> {out}"
    )


def _inspect_model_config_json(model_id_or_path: str) -> str:
    from helixa.config import FoldMetadata, HelixaArchConfig, HelixaEnsembleConfig
    from helixa.hub import resolve_model_source

    source = resolve_model_source(model_id_or_path)
    if source.is_file():
        if source.suffix != ".pt":
            raise ValueError(
                f"Expected a bundle directory with config.json or a .pt file, got {source}"
            )
        import hashlib

        import torch

        ckpt = torch.load(source, map_location="cpu", weights_only=True)
        arch = HelixaArchConfig(**ckpt.get("arch_cfg", {}))
        sd = ckpt["state_dict"]
        n_params = sum(
            int(v.numel())
            for k, v in sd.items()
            if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))
        )
        with open(source, "rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        fm = FoldMetadata(
            fold=int(ckpt.get("fold", 0)),
            filename=source.name,
            sha256=digest,
            y_mean=float(ckpt.get("y_mean", 0.0)),
            y_std=float(ckpt.get("y_std", 1.0)),
            cal_a=float(ckpt.get("cal_a", 1.0)),
            cal_b=float(ckpt.get("cal_b", 0.0)),
            best_epoch=ckpt.get("best_epoch"),
            val_metrics={k: float(v) for k, v in ckpt.get("val_metrics", {}).items()},
        )
        cfg = HelixaEnsembleConfig(
            cell_type=str(ckpt.get("cell_type", "K562")),
            n_params=n_params,
            arch=arch,
            folds=[fm],
        )
        return cfg.model_dump_json(indent=2)

    cfg_path = source / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Model directory '{source}' is missing config.json")
    cfg = HelixaEnsembleConfig.model_validate_json(cfg_path.read_text(encoding="utf-8"))
    return cfg.model_dump_json(indent=2)


@app.command()
def models(
    inspect: Annotated[
        str | None,
        typer.Option("--inspect", help="Inspect config.json of a local bundle or model alias."),
    ] = None,
) -> None:
    """List built-in Hugging Face model aliases or inspect a local model bundle."""
    if inspect is not None:
        console.print(_inspect_model_config_json(inspect))
        return

    from helixa.hub import list_registered_models

    table = Table(title="Helixa Pretrained Model Registry")
    table.add_column("Alias", style="bold cyan")
    table.add_column("Cell Type", style="bold")
    table.add_column("Hugging Face Repo", style="green")
    table.add_column("Description")
    for entry in list_registered_models():
        table.add_row(entry["alias"], entry["cell_type"], entry["repo_id"], entry["description"])
    console.print(table)


@app.command("fetch-motifs")
def fetch_motifs_cmd(
    output_path: Annotated[
        Path,
        typer.Option(
            "--output", "-o", help="Destination path for JASPAR CORE vertebrates MEME file."
        ),
    ] = Path("JASPAR2024_CORE_vertebrates.meme"),
) -> None:
    """Download the full JASPAR CORE vertebrates non-redundant MEME motif database."""
    from helixa.motifs import fetch_jaspar_human_core

    saved = fetch_jaspar_human_core(output_path)
    console.print(f"[bold green]Downloaded JASPAR motif database[/bold green] -> {saved}")
