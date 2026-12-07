"""Tests for batched ISM, pure-NumPy PWM motif scanning, and publication-ready plotting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from helixa.config import FoldMetadata, HelixaArchConfig, HelixaEnsembleConfig
from helixa.encoding import reverse_complement, write_fasta
from helixa.ism import compute_ism, load_ism_dir, run_mutagenesis_fasta
from helixa.model import HelixaEnsemble, HelixaModel, HelixaNet, count_parameters
from helixa.motifs import load_jaspar_motifs, load_meme_motifs, load_motifs, scan_ism_with_motifs
from helixa.plot import plot_ism, plot_training_curves, plot_validation_scatter


def _make_mini_ensemble() -> HelixaEnsemble:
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
    torch.manual_seed(42)
    net = HelixaNet(arch).eval()
    meta = FoldMetadata(
        fold=0, filename="fold0.safetensors", y_mean=2.0, y_std=1.2, cal_a=0.98, cal_b=0.1
    )
    model = HelixaModel(net=net, metadata=meta, device=torch.device("cpu"))
    return HelixaEnsemble(
        models=[model],
        config=HelixaEnsembleConfig(
            cell_type="K562",
            n_params=count_parameters(net),
            arch=arch,
            folds=[meta],
        ),
    )


def test_batched_ism_matches_manual_single_mutants() -> None:
    ens = _make_mini_ensemble()
    seq = "ACGTACGTATATAAAGGGGCGGCC"  # 24 bp
    res = compute_ism(ens, seq, header="test_prom", batch_size=16, scan_motifs=False)

    assert res.delta_matrix.shape == (len(seq), 4)
    assert res.importance.shape == (len(seq),)

    # Manually compute ref + 3 single-base mutants at positions 0, 10, 23
    ref_manual = float(ens.predict([seq])[0])
    assert np.isclose(res.ref_activity, ref_manual, atol=1e-5)

    bases = "ACGT"
    for pos in (0, 10, 23):
        ref_b = seq[pos]
        ref_idx = bases.index(ref_b)
        assert res.delta_matrix[pos, ref_idx] == 0.0
        non_ref_deltas = []
        for b_idx, b in enumerate(bases):
            if b == ref_b:
                continue
            mut_seq = seq[:pos] + b + seq[pos + 1 :]
            mut_pred = float(ens.predict([mut_seq])[0])
            expected_delta = mut_pred - ref_manual
            assert np.isclose(res.delta_matrix[pos, b_idx], expected_delta, atol=1e-5)
            non_ref_deltas.append(expected_delta)
        assert np.isclose(res.importance[pos], -np.mean(non_ref_deltas), atol=1e-5)


def test_motif_parsers_and_scanner_detects_both_strands(tmp_path: Path) -> None:
    # Bundled core promoter motif panel loads cleanly
    bundled = load_motifs(None)
    assert len(bundled) >= 15
    names = {m.alt_name for m in bundled}
    assert {"TBP", "SP1", "YY1", "ETS1", "GATA1", "ZBTB33"}.issubset(names)

    # JASPAR format parser test
    jaspar_p = tmp_path / "mini.jaspar"
    jaspar_p.write_text(
        ">MA0108.2 TBP\n"
        "A  [  4 92  4 90 86 88 72 35 ]\n"
        "C  [  2  2  2  2  2  2  4  8 ]\n"
        "G  [  2  2  2  2  2  4 14 45 ]\n"
        "T  [ 92  4 92  6 10  6 10 12 ]\n",
        encoding="utf-8",
    )
    j_motifs = load_jaspar_motifs(jaspar_p)
    assert len(j_motifs) == 1
    assert j_motifs[0].alt_name == "TBP"
    assert j_motifs[0].matrix.shape == (8, 4)
    assert np.allclose(j_motifs[0].matrix.sum(axis=1), 1.0, atol=1e-6)

    # Pure-NumPy scanner detects injected + strand TATA (pos 10..18) and - strand SP1 (pos 40..50)
    sp1_rc = reverse_complement("GGGGCGGGGC")
    bg = "ACACACACAC"  # neutral spacer
    seq = bg + "TATAAAAG" + bg + bg + "AA" + sp1_rc + bg
    deltas = np.zeros((len(seq), 4), dtype=np.float64)
    # Strong activating signal on TATA (mutations lower activity -> negative deltas)
    deltas[10:18, :] = -0.60
    for i in range(10, 18):
        deltas[i, "ACGT".index(seq[i])] = 0.0
    # Strong repressive signal on - strand SP1 (mutations raise activity -> positive deltas)
    deltas[40:50, :] = +0.50
    for i in range(40, 50):
        deltas[i, "ACGT".index(seq[i])] = 0.0

    hits = scan_ism_with_motifs(seq, deltas, bundled, pwm_rel_threshold=0.75, min_abs_effect=0.10)
    assert not hits.empty
    tbp_hits = hits[(hits["alt_name"] == "TBP") & (hits["strand"] == "+")]
    sp1_hits = hits[(hits["alt_name"] == "SP1") & (hits["strand"] == "-")]
    assert len(tbp_hits) >= 1
    assert tbp_hits.iloc[0]["role"] == "activator"
    assert tbp_hits.iloc[0]["ism_effect"] > 0.3
    assert len(sp1_hits) >= 1
    assert sp1_hits.iloc[0]["role"] == "repressor"
    assert sp1_hits.iloc[0]["ism_effect"] < -0.2

    # MEME parser round-trip on explicit file path
    meme_p = tmp_path / "m.meme"
    meme_p.write_text(
        "MEME version 4\n\nALPHABET= ACGT\n\nMOTIF M1 TESTTF\n"
        "letter-probability matrix: alength= 4 w= 4\n"
        " 0.9 0.03 0.04 0.03\n 0.03 0.9 0.04 0.03\n 0.03 0.04 0.9 0.03\n 0.03 0.04 0.03 0.9\n",
        encoding="utf-8",
    )
    m_list = load_meme_motifs(meme_p)
    assert len(m_list) == 1 and m_list[0].consensus == "ACGT"


def test_mutagenesis_fasta_special_headers_and_plotting(tmp_path: Path) -> None:
    ens = _make_mini_ensemble()
    fa = tmp_path / "promoters.fa"
    hdr1 = "CXCR4_chr2:136875708:136875939:-"
    hdr2 = "prom/1 | synthetic $test"
    seq1 = "ACACACACACTATAAAAGACACACACACGGGGGCGGGGACACACACAC"
    seq2 = "GCTAGCTAGCCAAGATGGCGCTAGCTAGCTTATCTCTAGCTAGCTAGC"
    write_fasta([(hdr1, seq1), (hdr2, seq2), ("A", seq1), ("A", seq1), ("A_2", seq2)], fa)

    ism_root = tmp_path / "ism_out"
    results = run_mutagenesis_fasta(
        ens, fa, ism_root, batch_size=32, min_abs_effect=0.0, pwm_rel_threshold=0.70
    )
    assert len(results) == 5
    # Duplicate/colliding names ("A", "A", "A_2") must all get distinct directories
    assert len({r.safe_id for r in results}) == 5

    # Original header preserved verbatim inside metadata.json while directory name is safe
    for orig_hdr, res in zip([hdr1, hdr2], results[:2], strict=True):
        seq_dir = ism_root / res.safe_id
        assert seq_dir.is_dir()
        assert "/" not in res.safe_id and ":" not in res.safe_id and " " not in res.safe_id
        meta = json.loads((seq_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["header"] == orig_hdr
        assert (seq_dir / f"mutagenesis_{res.safe_id}.tsv.gz").exists()
        assert (seq_dir / f"hits_{res.safe_id}.tsv.gz").exists()

        reloaded = load_ism_dir(seq_dir)
        assert reloaded.header == orig_hdr
        assert np.allclose(reloaded.delta_matrix, res.delta_matrix, atol=1e-5)

        # Publication-ready PNG and PDF plots
        png_p = plot_ism(seq_dir, tmp_path / f"{res.safe_id}.png")
        pdf_p = plot_ism(res, tmp_path / f"{res.safe_id}.pdf")
        assert png_p.exists() and png_p.stat().st_size > 1000
        assert pdf_p.exists() and pdf_p.stat().st_size > 1000

    # Training curves & validation scatter diagnostic plots
    hist = [
        {"epoch": 1, "train_loss": 0.65, "val_pearson_r": 0.72, "val_rmse": 1.25},
        {"epoch": 2, "train_loss": 0.45, "val_pearson_r": 0.84, "val_rmse": 0.98},
    ]
    curve_p = plot_training_curves(hist, tmp_path / "loss_per_epoch.png")
    assert curve_p.exists() and curve_p.stat().st_size > 1000

    rng = np.random.default_rng(0)
    yt = rng.normal(2.5, 1.5, size=200)
    yp = yt + rng.normal(0.0, 0.3, size=200)
    scat_p = plot_validation_scatter(
        yt,
        yp,
        {"pearson_r": 0.95, "spearman_r": 0.94, "rmse": 0.31, "r2": 0.91, "cal_slope": 0.99},
        "Validation Scatter",
        tmp_path / "validation_scatter.png",
    )
    assert scat_p.exists() and scat_p.stat().st_size > 1000
