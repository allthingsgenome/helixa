"""Tests for zero-shot promoter activity prediction and variant effect scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from helixa.config import FoldMetadata, HelixaArchConfig, HelixaEnsembleConfig
from helixa.encoding import write_fasta
from helixa.model import HelixaEnsemble, HelixaModel, HelixaNet, count_parameters
from helixa.predict import predict_fasta, predict_sequences, score_variants


def _make_mini_ensemble(n_folds: int = 2) -> HelixaEnsemble:
    arch = HelixaArchConfig(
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
    models = []
    for k in range(n_folds):
        torch.manual_seed(10 + k)
        net = HelixaNet(arch).eval()
        meta = FoldMetadata(
            fold=k,
            filename=f"fold{k}.safetensors",
            y_mean=2.0,
            y_std=1.5,
            cal_a=1.0,
            cal_b=0.1 * k,
        )
        models.append(HelixaModel(net=net, metadata=meta, device=torch.device("cpu")))
    return HelixaEnsemble(
        models=models,
        config=HelixaEnsembleConfig(
            cell_type="K562",
            n_params=count_parameters(models[0].net),
            arch=arch,
            folds=[m.metadata for m in models],
        ),
    )


def test_predict_sequences_and_fasta_output(tmp_path: Path) -> None:
    ens = _make_mini_ensemble(n_folds=2)
    seqs = ["ACGT" * 20, "TATAAA" + "GCGC" * 18]
    df = predict_sequences(ens, seqs, include_fold_std=True, batch_size=2)
    assert list(df.columns[:3]) == ["sequence", "header", "prediction_K562"]
    assert "prediction_std" in df.columns
    assert "fold_0" in df.columns and "fold_1" in df.columns
    assert np.all(np.isfinite(df["prediction_K562"].to_numpy()))

    fa = tmp_path / "promoters.fa"
    out_tsv = tmp_path / "preds.tsv"
    write_fasta([("P1_chr1:100-200:+", seqs[0]), ("P2", seqs[1])], fa)
    df_fa = predict_fasta(ens, fa, output_path=out_tsv, include_fold_std=True)
    assert out_tsv.exists()
    assert df_fa["header"].tolist() == ["P1_chr1:100-200:+", "P2"]
    reloaded = pd.read_csv(out_tsv, sep="\t")
    assert np.allclose(reloaded["prediction_K562"], df["prediction_K562"], atol=1e-5)


def test_score_variants_ref_alt_and_pos_ref_alt_tsv(tmp_path: Path) -> None:
    ens = _make_mini_ensemble(n_folds=2)
    base = "ACGT" * 25  # 100 bp
    alt_snv = base[:10] + "C" + base[11:]  # pos 10 is 'G' -> 'C'
    alt_ins = base[:10] + "GGG" + base[11:]

    # Schema 1: ref_seq / alt_seq
    tsv1 = tmp_path / "vars_seq.tsv"
    pd.DataFrame(
        {
            "id": ["v_snv", "v_ins"],
            "ref_seq": [base, base],
            "alt_seq": [alt_snv, alt_ins],
        }
    ).to_csv(tsv1, sep="\t", index=False)

    out1 = tmp_path / "scored1.tsv"
    res1 = score_variants(ens, tsv1, output_path=out1, batch_size=4)
    assert out1.exists()
    assert len(res1) == 2
    assert np.allclose(
        res1["delta_activity"], res1["alt_activity"] - res1["ref_activity"], atol=1e-6
    )
    assert np.all(res1["delta_std"].to_numpy() >= 0.0)

    # Schema 2: sequence / pos / ref / alt (0-based)
    tsv2 = tmp_path / "vars_pos.tsv"
    pd.DataFrame(
        {
            "id": ["v_snv", "v_ins"],
            "sequence": [base, base],
            "pos": [10, 10],
            "ref": ["G", "G"],
            "alt": ["C", "GGG"],
        }
    ).to_csv(tsv2, sep="\t", index=False)
    res2 = score_variants(ens, tsv2, batch_size=4)
    assert np.allclose(res2["delta_activity"], res1["delta_activity"], atol=1e-6)

    # Mismatched REF allele raises ValueError
    tsv_bad = tmp_path / "vars_bad.tsv"
    pd.DataFrame(
        {"id": ["bad"], "sequence": [base], "pos": [10], "ref": ["A"], "alt": ["C"]}
    ).to_csv(tsv_bad, sep="\t", index=False)
    with pytest.raises(ValueError, match="REF mismatch"):
        score_variants(ens, tsv_bad)


def test_score_variants_vcf_snv_and_indel(tmp_path: Path) -> None:
    ens = _make_mini_ensemble(n_folds=2)
    ref_fa = tmp_path / "ref.fa"
    chrom_seq = "ACGT" * 60  # 240 bp; 1-based pos 120 is index 119 -> 'T'
    write_fasta([("chr1", chrom_seq)], ref_fa)

    vcf = tmp_path / "variants.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t120\trs_snv\tT\tA,C\t.\tPASS\t.\n"
        "chr1\t121\trs_del\tAC\tA\t.\tPASS\t.\n"
        "chr1\t121\trs_sv\tA\t<DEL>\t.\tPASS\t.\n",
        encoding="utf-8",
    )

    df = score_variants(ens, vcf, reference_fasta=ref_fa, window_size=100, batch_size=8)
    # Multi-allelic SNV (A, C) + deletion = 3 rows (symbolic <DEL> skipped cleanly)
    assert len(df) == 3
    assert df["id"].tolist() == ["rs_snv", "rs_snv", "rs_del"]
    assert df["alt"].tolist() == ["A", "C", "A"]
    assert np.allclose(df["delta_activity"], df["alt_activity"] - df["ref_activity"], atol=1e-6)
