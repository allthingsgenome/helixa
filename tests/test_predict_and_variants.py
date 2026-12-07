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


def test_vcf_fai_and_streaming_parity_multiallelic_and_edge_windows(tmp_path: Path) -> None:
    import gzip

    from helixa.predict import _load_vcf_variants, _parse_fai

    c1 = "acgtNRY" + "ACGT" * 58 + "ttgg"  # 243 bp (mixed case + IUPAC)
    c2 = "GGCC" * 40  # 160 bp
    c_unused = "AAAA" * 100

    # Write LF FASTA + valid samtools .fai index
    def _write_wrapped_and_fai(fa_path: Path, eol: bytes, lw: int = 50) -> None:
        buf = bytearray()
        fai_lines: list[str] = []
        for name, seq in (("chr1", c1), ("chrUnused", c_unused), ("chr2", c2)):
            buf.extend(f">{name} extra desc".encode("ascii") + eol)
            offset = len(buf)
            for i in range(0, len(seq), lw):
                buf.extend(seq[i : i + lw].encode("ascii") + eol)
            fai_lines.append(f"{name}\t{len(seq)}\t{offset}\t{lw}\t{lw + len(eol)}\n")
        fa_path.write_bytes(bytes(buf))
        Path(f"{fa_path}.fai").write_text("".join(fai_lines), encoding="utf-8")

    fa_fai_lf = tmp_path / "ref_lf.fa"
    fa_fai_crlf = tmp_path / "ref_crlf.fa"
    fa_stream = tmp_path / "ref_stream.fa"
    fa_gz = tmp_path / "ref.fa.gz"

    _write_wrapped_and_fai(fa_fai_lf, b"\n")
    _write_wrapped_and_fai(fa_fai_crlf, b"\r\n")
    fa_stream.write_bytes(fa_fai_lf.read_bytes())  # no .fai companion
    with gzip.open(fa_gz, "wb") as fh:
        fh.write(fa_fai_lf.read_bytes())

    assert "chr1" in _parse_fai(Path(f"{fa_fai_lf}.fai"))

    vcf = tmp_path / "vars.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t2\tnear_start\tCG\tAA,T\t.\tPASS\t.\n"
        "chr1\t5\tiupac_ok\tN\tA\t.\tPASS\t.\n"
        "chr1\t241\tnear_end\tTG\tCC\t.\tPASS\t.\n"
        "chr2\t80\t.\tC\tG,*\t.\tPASS\t.\n"
        "chrMissing\t10\tmiss\tA\tC\t.\tPASS\t.\n"
        "chr1\t9999\toob\tA\tC\t.\tPASS\t.\n",
        encoding="utf-8",
    )

    m_stream, r_stream, a_stream = _load_vcf_variants(vcf, fa_stream, window_size=100)
    m_gz, r_gz, a_gz = _load_vcf_variants(vcf, fa_gz, window_size=100)
    m_lf, r_lf, a_lf = _load_vcf_variants(vcf, fa_fai_lf, window_size=100)
    m_crlf, r_crlf, a_crlf = _load_vcf_variants(vcf, fa_fai_crlf, window_size=100)

    assert len(m_stream) == 5
    assert m_stream == m_gz == m_lf == m_crlf
    assert r_stream == r_gz == r_lf == r_crlf
    assert a_stream == a_gz == a_lf == a_crlf

    # REF mismatch preserves exact uppercase IUPAC char in error message
    bad_vcf = tmp_path / "bad.vcf"
    bad_vcf.write_text(
        "#CHROM\tPOS\tID\tREF\tALT\nchr1\t6\tbad1\tA\tC\n", encoding="utf-8"
    )
    for ref_p in (fa_stream, fa_fai_lf):
        with pytest.raises(ValueError, match="reference FASTA has 'R'"):
            _load_vcf_variants(bad_vcf, ref_p, window_size=100)


def test_score_variants_deduplication_parity(tmp_path: Path) -> None:
    ens = _make_mini_ensemble(n_folds=2)
    base = "ACGT" * 25
    alts = [base[:i] + "C" + base[i + 1 :] for i in range(0, 12, 2)]
    # Repeat both ref_seq (all 8 rows share base) and some alt_seq
    ref_list = [base] * 8
    alt_list = alts + alts[:2]
    tsv = tmp_path / "tiled.tsv"
    pd.DataFrame({"ref_seq": ref_list, "alt_seq": alt_list}).to_csv(tsv, sep="\t", index=False)

    seen_rows: list[int] = []
    orig_predict_codes = ens.predict_codes

    def _spy_predict_codes(codes: np.ndarray, **kwargs: object) -> object:
        seen_rows.append(int(codes.shape[0]))
        return orig_predict_codes(codes, **kwargs)  # type: ignore[call-overload]

    ens.predict_codes = _spy_predict_codes  # type: ignore[method-assign]
    res = score_variants(ens, tsv, batch_size=4)
    ens.predict_codes = orig_predict_codes  # type: ignore[method-assign]

    # 1 unique ref + 6 unique alts = 7 unique sequences (< 16 total ref+alt)
    assert seen_rows == [7]

    all_mean, all_folds = ens.predict(ref_list + alt_list, batch_size=4, return_fold_preds=True)
    ref_exp = all_mean[:8]
    alt_exp = all_mean[8:]
    delta_exp = alt_exp - ref_exp
    assert np.allclose(res["ref_activity"].to_numpy(), ref_exp, atol=1e-6)
    assert np.allclose(res["alt_activity"].to_numpy(), alt_exp, atol=1e-6)
    assert np.allclose(res["delta_activity"].to_numpy(), delta_exp, atol=1e-6)
    assert np.all(res["ref_activity"].to_numpy() == res["ref_activity"].iloc[0])


def test_load_tabular_variants_wide_columns_and_errors(tmp_path: Path) -> None:
    from helixa.predict import _load_tabular_variants

    base = "ACGT" * 10
    # Wide TSV without 'id' column (schema 1)
    tsv1 = tmp_path / "wide1.tsv"
    pd.DataFrame(
        {
            "unused_x": ["u1", "u2"],
            "ref_seq": [base, base],
            "alt_seq": ["CCGT" + base[4:], "TCGT" + base[4:]],
            "unused_y": [1, 2],
        }
    ).to_csv(tsv1, sep="\t", index=False)
    m1, r1, a1 = _load_tabular_variants(tsv1)
    assert [row["id"] for row in m1] == ["var_0", "var_1"]
    assert len(r1) == 2 and len(a1) == 2

    # Wide CSV with one_based=True (schema 2)
    csv2 = tmp_path / "wide2.csv"
    pd.DataFrame(
        {
            "extra": [9],
            "sequence": [base.lower()],
            "pos": [1],
            "ref": ["a"],
            "alt": ["g"],
        }
    ).to_csv(csv2, index=False)
    m2, r2, a2 = _load_tabular_variants(csv2, one_based=True)
    assert m2 == [{"id": "var_0", "pos": 1, "ref": "A", "alt": "G"}]
    assert r2 == [base] and a2 == ["G" + base[1:]]

    # Missing required columns must still report all header columns
    bad = tmp_path / "bad.tsv"
    pd.DataFrame({"foo": [1], "bar": [2]}).to_csv(bad, sep="\t", index=False)
    with pytest.raises(ValueError, match="foo"):
        _load_tabular_variants(bad)


def test_predict_sequences_no_fold_std_parity() -> None:
    ens = _make_mini_ensemble(n_folds=2)
    seqs = ["ACGT" * 15, "TATA" * 15]
    seen_flags: list[bool] = []
    orig = ens.predict_codes

    def _spy(codes: np.ndarray, batch_size: int = 512, return_fold_preds: bool = False) -> object:
        seen_flags.append(bool(return_fold_preds))
        return orig(  # type: ignore[call-overload]
            codes, batch_size=batch_size, return_fold_preds=return_fold_preds
        )

    ens.predict_codes = _spy  # type: ignore[method-assign]
    df_no_std = predict_sequences(ens, seqs, include_fold_std=False, batch_size=2)
    df_std = predict_sequences(ens, seqs, include_fold_std=True, batch_size=2)
    ens.predict_codes = orig  # type: ignore[method-assign]

    assert seen_flags == [False, True]
    assert list(df_no_std.columns) == ["sequence", "header", "prediction_K562"]
    assert np.allclose(
        df_no_std["prediction_K562"].to_numpy(), df_std["prediction_K562"].to_numpy(), atol=1e-12
    )
