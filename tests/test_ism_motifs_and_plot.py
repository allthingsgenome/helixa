"""Tests for batched ISM, pure-NumPy PWM motif scanning, and publication-ready plotting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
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


def test_compiled_motif_scan_parity_tiebreaking_and_mutation_safety(tmp_path: Path) -> None:
    from numpy.lib.stride_tricks import sliding_window_view

    from helixa.encoding import BASE_LUT
    from helixa.motifs import MotifPWM, compile_motifs, parse_jaspar_text

    # Palindromic motif (ACGT) produces exact ties between '+' and '-' strands at every match
    pal = np.array(
        [
            [0.91, 0.03, 0.03, 0.03],
            [0.03, 0.91, 0.03, 0.03],
            [0.03, 0.03, 0.91, 0.03],
            [0.03, 0.03, 0.03, 0.91],
        ],
        dtype=np.float64,
    )
    motifs = [
        MotifPWM(name="M_PAL_1", alt_name="PAL1", matrix=pal.copy(), consensus="ACGT"),
        MotifPWM(name="M_PAL_2", alt_name="PAL2", matrix=pal.copy(), consensus="ACGT"),
        *load_motifs(None),
    ]

    # Sequence with repeated palindromes, N bases, and uniform importance window to force ties
    seq = "NNNNACGTACACGTACGTNNNNTATAAAAGNNNN" + reverse_complement("GGGGCGGGGC") + "NNNN"
    rng = np.random.default_rng(7)
    deltas = rng.normal(0.0, 0.01, size=(len(seq), 4))
    deltas[4:18, :] = -0.40  # uniform strong activating block across overlapping ACGTs
    deltas[22:30, :] = -0.60  # TATA
    deltas[34:44, :] = +0.50  # SP1 RC
    for i, ch in enumerate(seq):
        if ch in "ACGT":
            deltas[i, "ACGT".index(ch)] = 0.0

    # Reference pure-Python per-motif scanner (matches original algorithm exactly)
    def _ref_scan(
        s: str, ism_d: np.ndarray, mlist: list[MotifPWM], thr: float, min_eff: float, pc: float
    ) -> pd.DataFrame:
        codes = BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
        imp = np.array(
            [
                -float(np.delete(ism_d[i], int(codes[i])).mean())
                if int(codes[i]) < 4
                else -float(ism_d[i].mean())
                for i in range(len(s))
            ],
            dtype=np.float64,
        )
        cs = np.concatenate([[0.0], np.cumsum(imp)])
        raw_hits = []
        for m_idx, m in enumerate(mlist):
            w = m.matrix.shape[0]
            if w > len(s):
                continue
            ppm = (m.matrix + pc) / (m.matrix + pc).sum(axis=1, keepdims=True)
            lo_f = np.log2(ppm / 0.25)
            lo_r = lo_f[::-1, ::-1].copy()
            min_s, max_s = float(lo_f.min(axis=1).sum()), float(lo_f.max(axis=1).sum())
            denom = max(max_s - min_s, 1e-8)
            wins = sliding_window_view(codes, w)
            pidx = np.arange(w)
            weff = (cs[w:] - cs[:-w]) / float(w)
            cands = []
            for strand, lo in (("+", lo_f), ("-", lo_r)):
                lo_pad = np.concatenate([lo, np.zeros((w, 1))], axis=1)
                sc = lo_pad[pidx[None, :], wins].sum(axis=1)
                rel = (sc - min_s) / denom
                for st in np.flatnonzero((rel >= thr) & (np.abs(weff) >= min_eff)):
                    si = int(st)
                    cands.append(
                        (
                            m_idx,
                            m.name,
                            m.alt_name,
                            si,
                            si + w,
                            strand,
                            s[si : si + w],
                            float(sc[si]),
                            float(rel[si]),
                            float(weff[si]),
                            "activator" if float(weff[si]) >= 0.0 else "repressor",
                        )
                    )
            cands.sort(key=lambda h: (abs(h[9]) * h[8], h[8]), reverse=True)
            kept = []
            for c in cands:
                if not any(abs(c[3] - k[3]) < w for k in kept):
                    kept.append(c)
            raw_hits.extend(kept)
        raw_hits.sort(key=lambda h: (-abs(h[9]), h[0]))
        cols = [
            "motif",
            "alt_name",
            "start",
            "end",
            "strand",
            "matched_seq",
            "pwm_score",
            "pwm_rel_score",
            "ism_effect",
            "role",
        ]
        return pd.DataFrame([h[1:] for h in raw_hits], columns=cols)

    ref_df = _ref_scan(seq, deltas, motifs, thr=0.75, min_eff=0.05, pc=0.01)
    compiled = compile_motifs(motifs, pseudocount=0.01)
    got_seq = scan_ism_with_motifs(seq, deltas, motifs, pwm_rel_threshold=0.75, min_abs_effect=0.05)
    got_cmp = scan_ism_with_motifs(
        seq, deltas, compiled, pwm_rel_threshold=0.75, min_abs_effect=0.05
    )

    assert len(got_seq) == len(ref_df) > 0
    for col in ("motif", "alt_name", "start", "end", "strand", "matched_seq", "role"):
        assert got_seq[col].tolist() == ref_df[col].tolist()
        assert got_cmp[col].tolist() == ref_df[col].tolist()
    for col in ("pwm_score", "pwm_rel_score", "ism_effect"):
        assert np.allclose(got_seq[col].to_numpy(), ref_df[col].to_numpy(), atol=1e-13)
        assert np.allclose(got_cmp[col].to_numpy(), ref_df[col].to_numpy(), atol=1e-13)

    # All-below-threshold active-window skip returns empty DataFrame with exact columns
    empty_hits = scan_ism_with_motifs(seq, deltas, compiled, min_abs_effect=99.0)
    assert empty_hits.empty and list(empty_hits.columns) == list(ref_df.columns)

    # Mutating a caller-owned MotifPWM matrix must NEVER serve stale compiled scores
    mut_mat = np.array([[0.97, 0.01, 0.01, 0.01]] * 4, dtype=np.float64)  # AAAA
    mut_m = MotifPWM(name="MUT", alt_name="MUT", matrix=mut_mat, consensus="AAAA")
    test_s = "AAAACCCC"
    test_imp = np.full(8, 0.5, dtype=np.float64)
    h_before = scan_ism_with_motifs(test_s, test_imp, [mut_m], pwm_rel_threshold=0.9)
    assert h_before["matched_seq"].tolist() == ["AAAA"]
    mut_mat[:] = np.array([[0.01, 0.97, 0.01, 0.01]] * 4, dtype=np.float64)  # mutate to CCCC
    h_after = scan_ism_with_motifs(test_s, test_imp, [mut_m], pwm_rel_threshold=0.9)
    assert h_after["matched_seq"].tolist() == ["CCCC"]

    # Bundled motifs cached & read-only, plus .txt JASPAR via parse_jaspar_text
    from helixa.motifs import _get_or_compile_motifs

    b1 = load_motifs(None)
    b2 = load_motifs(None)
    assert b1[0].matrix is b2[0].matrix
    assert not b1[0].matrix.flags.writeable
    assert _get_or_compile_motifs(b1, 0.01) is _get_or_compile_motifs(b2, 0.01)

    # Custom read-only MotifPWM must NOT rely on unsafe id(matrix) caching
    ro_mat = np.array([[0.97, 0.01, 0.01, 0.01]] * 4, dtype=np.float64)  # AAAA
    ro_mat.setflags(write=False)
    ro_m = MotifPWM(name="RO_CUSTOM", alt_name="RO_CUSTOM", matrix=ro_mat, consensus="AAAA")
    h_ro1 = scan_ism_with_motifs(test_s, test_imp, [ro_m], pwm_rel_threshold=0.9)
    assert h_ro1["matched_seq"].tolist() == ["AAAA"]
    ro_mat.setflags(write=True)
    ro_mat[:] = np.array([[0.01, 0.97, 0.01, 0.01]] * 4, dtype=np.float64)  # CCCC (same id)
    ro_mat.setflags(write=False)
    h_ro2 = scan_ism_with_motifs(test_s, test_imp, [ro_m], pwm_rel_threshold=0.9)
    assert h_ro2["matched_seq"].tolist() == ["CCCC"]

    txt_jaspar = tmp_path / "m.txt"
    txt_text = ">MA0001.1 TEST\nA [ 9 1 1 1 ]\nC [ 1 9 1 1 ]\nG [ 1 1 9 1 ]\nT [ 1 1 1 9 ]\n"
    txt_jaspar.write_text(txt_text, encoding="utf-8")
    assert (
        load_motifs(txt_jaspar)[0].consensus == parse_jaspar_text(txt_text)[0].consensus == "ACGT"
    )


def test_vectorized_ism_and_superbatch_fasta_parity(tmp_path: Path) -> None:
    ens = _make_mini_ensemble()
    # Edge cases in compute_ism: N base + sequence exceeding model_seq_len=600? Use tiny seq_len=128
    arch_small = HelixaArchConfig(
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
    torch.manual_seed(99)
    net_s = HelixaNet(arch_small).eval()
    meta_s = FoldMetadata(
        fold=0, filename="f0.safetensors", y_mean=1.0, y_std=1.0, cal_a=1.0, cal_b=0.0
    )
    ens_s = HelixaEnsemble(
        models=[HelixaModel(net=net_s, metadata=meta_s, device=torch.device("cpu"))],
        config=HelixaEnsembleConfig(
            cell_type="K562", n_params=count_parameters(net_s), arch=arch_small, folds=[meta_s]
        ),
    )
    long_seq = "ACGTNACGT" + "TGCA" * 35  # 149 bp > 128 - 7 = 121 active bases
    res_long = compute_ism(ens_s, long_seq, batch_size=32, scan_motifs=False)
    assert res_long.delta_matrix.shape == (len(long_seq), 4)
    # Inactive positions beyond model_seq_len - a5_len must remain 0
    assert np.all(res_long.delta_matrix[121:] == 0.0)
    # Position 4 ('N') has all 4 bases mutated -> importance is -mean of all 4 deltas
    assert np.isclose(res_long.importance[4], -res_long.delta_matrix[4].mean(), atol=1e-12)

    # Super-batched run_mutagenesis_fasta across 8 multi-length sequences
    fa = tmp_path / "multi.fa"
    recs = [
        (f"prom_{i}", ("ACGT" * (6 + (i % 4))) + "TATAAAAG" + ("GCGC" * 4))
        for i in range(8)
    ]
    write_fasta(recs, fa)

    call_count = 0
    orig_predict_codes = ens.predict_codes

    def _spy(codes: np.ndarray, **kwargs: object) -> object:
        nonlocal call_count
        call_count += 1
        return orig_predict_codes(codes, **kwargs)  # type: ignore[call-overload]

    ens.predict_codes = _spy  # type: ignore[method-assign]
    out_dir = tmp_path / "ism_super"
    results = run_mutagenesis_fasta(
        ens, fa, out_dir, batch_size=16, min_abs_effect=0.0, pwm_rel_threshold=0.70
    )
    ens.predict_codes = orig_predict_codes  # type: ignore[method-assign]

    # Super-batching must combine sequences into fewer predict_codes calls than len(recs)
    assert call_count < len(recs)
    assert len(results) == len(recs)

    for (hdr, seq), res in zip(recs, results, strict=True):
        ref = compute_ism(
            ens,
            seq,
            header=hdr,
            safe_id=res.safe_id,
            batch_size=16,
            min_abs_effect=0.0,
            pwm_rel_threshold=0.70,
        )
        assert np.isclose(res.ref_activity, ref.ref_activity, atol=1e-5)
        assert np.allclose(res.delta_matrix, ref.delta_matrix, atol=1e-5)
        assert np.allclose(res.importance, ref.importance, atol=1e-5)
        reloaded = load_ism_dir(out_dir / res.safe_id)
        assert np.array_equal(reloaded.delta_matrix, res.delta_matrix)
        assert np.array_equal(reloaded.importance, res.importance)


def test_plot_ism_empty_pos_neg_masks(tmp_path: Path) -> None:
    from helixa.ism import ISMResult

    empty_hits = pd.DataFrame(
        columns=[
            "motif",
            "alt_name",
            "start",
            "end",
            "strand",
            "matched_seq",
            "pwm_score",
            "pwm_rel_score",
            "ism_effect",
            "role",
        ]
    )
    seq_short = "ACGT" * 20
    seq_600 = "ACGT" * 150
    cases = [
        ("all_pos", seq_short, np.linspace(0.05, 0.5, len(seq_short))),
        ("all_neg", seq_short, np.linspace(-0.5, -0.05, len(seq_short))),
        ("all_zero", seq_short, np.zeros(len(seq_short), dtype=np.float64)),
        ("mixed_600", seq_600, np.sin(np.linspace(0.0, 12.0, len(seq_600))) * 0.4),
    ]
    for name, seq, imp in cases:
        dm = np.zeros((len(seq), 4), dtype=np.float64)
        dm[:, 0] = -imp
        res = ISMResult(
            header=f"prom_{name}",
            safe_id=f"prom_{name}",
            sequence=seq,
            ref_activity=2.1,
            delta_matrix=dm,
            importance=imp,
            motif_hits=empty_hits,
        )
        p_png = plot_ism(res, tmp_path / f"{name}.png", dpi=100)
        assert p_png.exists() and p_png.stat().st_size > 1000
    p_pdf = plot_ism(
        ISMResult(
            header="prom_600",
            safe_id="prom_600",
            sequence=seq_600,
            ref_activity=2.1,
            delta_matrix=np.zeros((len(seq_600), 4), dtype=np.float64),
            importance=np.sin(np.linspace(0.0, 12.0, len(seq_600))) * 0.4,
            motif_hits=empty_hits,
        ),
        tmp_path / "mixed_600.pdf",
        dpi=100,
    )
    assert p_pdf.exists() and p_pdf.stat().st_size > 1000
