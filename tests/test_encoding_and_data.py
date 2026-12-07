"""Tests for DNA sequence encoding, FASTA I/O, header sanitization, and data loaders."""

from __future__ import annotations

import gzip
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from helixa.data import (
    BatchedCSRFragmentDataset,
    load_bed_fasta_dataset,
    load_csr_dir,
    load_dataset,
    load_parm_hdf5,
    load_tsv_dataset,
)
from helixa.encoding import (
    ADAPTOR_3P,
    ADAPTOR_5P,
    ONEHOT_TABLE_CPU,
    SEQ_LEN,
    codes_to_onehot,
    encode_wrapped_seq_to_uint8,
    pad_codes_centered,
    read_fasta,
    sanitize_header,
    validate_dna_sequence,
    write_fasta,
)


def test_encode_wrapped_seq_handles_lowercase_iupac_short_and_truncation() -> None:
    # Lowercase + IUPAC N/R/Y -> mapped to 0..4
    codes = encode_wrapped_seq_to_uint8("acgtNRY")
    expected_len = len(ADAPTOR_5P) + 7 + len(ADAPTOR_3P)
    assert codes.shape == (expected_len,)
    assert codes.dtype == np.uint8
    body = codes[len(ADAPTOR_5P) : len(ADAPTOR_5P) + 7]
    assert body.tolist() == [0, 1, 2, 3, 4, 4, 4]

    # Exact truncation at SEQ_LEN=600 matching (ADAPTOR_5P + seq + ADAPTOR_3P)[:600]
    long_seq = "A" * 650
    long_codes = encode_wrapped_seq_to_uint8(long_seq)
    assert long_codes.shape == (SEQ_LEN,)
    assert long_codes[: len(ADAPTOR_5P)].tolist() == [1, 0, 2, 3, 2, 0, 3]
    assert np.all(long_codes[len(ADAPTOR_5P) :] == 0)

    # Empty / whitespace sequence raises clear ValueError
    with pytest.raises(ValueError, match="empty"):
        validate_dna_sequence("   \n\t ")
    with pytest.raises(ValueError, match="empty"):
        encode_wrapped_seq_to_uint8("")


def test_pad_codes_centered_and_onehot_zero_padding() -> None:
    seqs = ["ACGT" * 4, "GCTA" * 150]
    padded = pad_codes_centered(seqs, seq_len=SEQ_LEN)
    assert padded.shape == (2, SEQ_LEN)
    assert padded.dtype == np.uint8
    # Short sequence has centered zero-padding (code 4) on both sides
    assert padded[0, 0] == 4
    assert padded[0, -1] == 4
    # Full-length sequence fills all 600 bp
    assert np.all(padded[1] < 4)

    onehot = codes_to_onehot(torch.from_numpy(padded), ONEHOT_TABLE_CPU)
    assert onehot.shape == (2, 4, SEQ_LEN)
    # Zero padding must encode to [0, 0, 0, 0], never [0.25, ...]
    assert torch.all(onehot[0, :, 0] == 0.0)
    assert torch.allclose(onehot[1].sum(dim=0), torch.ones(SEQ_LEN))


def test_fasta_roundtrip_plain_and_gzip(tmp_path: Path) -> None:
    records = [
        ("CXCR4_chr2:136875708:136875939:-", "ACGTACGTACGT"),
        ("prom/2 | synthetic", "TTTTAAAACCCCGGGG"),
    ]
    plain = tmp_path / "test.fa"
    gz = tmp_path / "test.fa.gz"
    write_fasta(records, plain)
    assert read_fasta(plain) == records

    with gzip.open(gz, "wt", encoding="utf-8") as fh:
        fh.write(plain.read_text(encoding="utf-8"))
    assert read_fasta(gz) == records


def test_sanitize_header_preserves_uniqueness_and_removes_unsafe_chars() -> None:
    s1 = sanitize_header("CXCR4_chr2:136875708:136875939:-")
    s2 = sanitize_header("prom/1 | test gene")
    assert "/" not in s1 and ":" not in s1
    assert "/" not in s2 and " " not in s2 and "|" not in s2
    assert s1.startswith("CXCR4_chr2")
    assert len(s1) > 0 and len(s2) > 0
    assert sanitize_header("prom/1") != sanitize_header("prom:1")


def test_load_tsv_csv_filters_nonfinite_targets(tmp_path: Path) -> None:
    tsv = tmp_path / "train.tsv"
    pd.DataFrame(
        {
            "sequence": ["ACGT" * 20, "CGTA" * 20, "TTTT" * 20, "GGGG" * 20],
            "activity": [1.5, float("nan"), float("inf"), 3.25],
            "feature": ["F1", "F1", "F2", "F2"],
        }
    ).to_csv(tsv, sep="\t", index=False)

    bundle = load_tsv_dataset(tsv, seq_col="sequence", target_col="activity", feat_col="feature")
    assert len(bundle.targets) == 2
    assert bundle.n_dropped_nonfinite == 2
    assert np.allclose(bundle.targets, [1.5, 3.25])
    assert bundle.feat_ids is not None and len(bundle.feat_ids) == 2

    # Auto-dispatch via load_dataset works identically
    auto_bundle = load_dataset([tsv], fmt="auto", seq_col="sequence", target_col="activity")
    assert len(auto_bundle.targets) == 2


def test_load_bed_fasta_and_reverse_complement(tmp_path: Path) -> None:
    fa = tmp_path / "ref.fa"
    write_fasta([("chr1", "AAAACCCCGGGGTTTTACGTACGT")], fa)
    bed = tmp_path / "frags.bed"
    pd.DataFrame(
        {
            "chr": ["chr1", "chr1", "chr1", "chrMissing", "chr1"],
            "start": [0, 0, 0, 0, 20],
            "end": [8, 8, 8, 8, 999],
            "strand": ["+", "-", "+", "+", "+"],
            "Log2RPM_K562": [2.0, 4.0, float("-inf"), 1.0, 1.5],
            "FEAT": ["P1", "P1", "P2", "P3", "P4"],
            "FEATsense": [True, False, True, True, True],
            "FEATtype": [0, 0, 0, 0, 0],
        }
    ).to_csv(bed, sep="\t", index=False)

    bundle = load_bed_fasta_dataset(bed, fa, target_col="Log2RPM_K562")
    assert len(bundle.targets) == 2
    assert bundle.n_dropped_nonfinite == 1
    assert bundle.sense is not None and bundle.sense.tolist() == [1, 0]
    # Plus-strand chr1[0:8] = "AAAACCCC" -> [0,0,0,0,1,1,1,1]
    frag0 = bundle.seq_concat[bundle.offsets[0] : bundle.offsets[1]]
    assert frag0[len(ADAPTOR_5P) : len(ADAPTOR_5P) + 8].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    # Minus-strand RC of chr1[0:8] ("AAAACCCC") = "GGGGTTTT" -> [2,2,2,2,3,3,3,3]
    frag1 = bundle.seq_concat[bundle.offsets[1] : bundle.offsets[2]]
    assert frag1[len(ADAPTOR_5P) : len(ADAPTOR_5P) + 8].tolist() == [2, 2, 2, 2, 3, 3, 3, 3]


def test_load_csr_dir_and_batched_dataset(tmp_path: Path) -> None:
    tsv = tmp_path / "data.tsv"
    pd.DataFrame(
        {"sequence": ["ACGT" * 25, "TGCA" * 30, "AAAA" * 15], "activity": [1.0, 2.0, 3.0]}
    ).to_csv(tsv, sep="\t", index=False)
    b = load_tsv_dataset(tsv)
    csr_dir = tmp_path / "csr"
    csr_dir.mkdir()
    np.save(csr_dir / "fold0_seq.npy", b.seq_concat)
    np.save(csr_dir / "fold0_offsets.npy", b.offsets)
    np.save(csr_dir / "fold0_targets.npy", b.targets)

    loaded = load_csr_dir(csr_dir, ["fold0"])
    assert len(loaded.targets) == 3
    ds = BatchedCSRFragmentDataset(
        loaded.seq_concat,
        loaded.offsets,
        loaded.targets,
        batch_size=2,
        random_pad=False,
        shuffle=False,
        seed=0,
    )
    assert len(ds) == 2
    x0, y0 = ds[0]
    assert x0.shape == (2, SEQ_LEN)
    assert y0.shape == (2,)


def test_load_parm_hdf5_onehot_and_string_schemas(tmp_path: Path) -> None:
    # Schema A: PARM-style one-hot (N, 4, L) + cell-type dataset (including 0.25 N encoding)
    h5_onehot = tmp_path / "fold0.hdf5"
    oh = np.zeros((3, 4, 60), dtype=np.float32)
    oh[0, 0, 10:50] = 1.0  # A's
    oh[0, :, 20] = 0.25  # Uniform [0.25]*4 N base must map to code 4, not A (0)
    oh[1, 1, 5:45] = 1.0  # C's
    oh[2, 2, 0:60] = 1.0  # G's
    with h5py.File(h5_onehot, "w") as fh:
        fh.create_dataset("X", data=oh)
        fh.create_dataset("K562", data=np.array([1.2, np.nan, 3.4], dtype=np.float32))

    b = load_parm_hdf5([h5_onehot], cell_type="K562")
    assert len(b.targets) == 2
    assert b.n_dropped_nonfinite == 1
    assert np.allclose(b.targets, [1.2, 3.4])
    # Verify non-zero region recovered accurately and [0.25]*4 mapped to code 4
    s0 = b.seq_concat[b.offsets[0] : b.offsets[1]]
    assert len(s0) == 40
    assert s0[10] == 4
    assert np.all(np.delete(s0, 10) == 0)

    # Schema B: string sequences dataset
    h5_str = tmp_path / "str.hdf5"
    with h5py.File(h5_str, "w") as fh:
        fh.create_dataset("sequences", data=np.array([b"ACGTACGT", b"TTTTGGGG"]))
        fh.create_dataset("activity", data=np.array([0.5, 2.5], dtype=np.float32))
    b2 = load_parm_hdf5([h5_str])
    assert len(b2.targets) == 2
    assert np.allclose(b2.targets, [0.5, 2.5])


def test_constants_module_is_torch_free() -> None:
    import subprocess
    import sys

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    # Load _constants.py and config.py directly to verify neither depends on torch
    code = (
        "import importlib.util, sys, types; "
        f"pkg = types.ModuleType('helixa'); pkg.__path__ = [{src_dir + '/helixa'!r}]; "
        "sys.modules['helixa'] = pkg; "
        "from helixa._constants import ADAPTOR_5P, ADAPTOR_3P, SEQ_LEN; "
        "import helixa.config; "
        "assert ADAPTOR_5P == 'CAGTGAT' and ADAPTOR_3P == 'CACGACG' and SEQ_LEN == 600; "
        "assert 'torch' not in sys.modules"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": src_dir, "PATH": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_reverse_complement_fast_path_edge_cases() -> None:
    from helixa.encoding import reverse_complement

    cases = [
        "",
        "ACGTacgt",
        "NRYWSMKBDHV",
        "ACGT 123\t\n",
        "ACGTé\u00a0Ω",
    ]
    comp = {"A": "T", "C": "G", "G": "C", "T": "A", "a": "t", "c": "g", "g": "c", "t": "a"}
    for seq in cases:
        expected = "".join(comp.get(ch, "N") for ch in reversed(seq))
        assert reverse_complement(seq) == expected


def test_encoding_edge_cases_non_ascii_whitespace_and_short_max_len() -> None:
    from helixa.encoding import (
        BASE_LUT,
        encode_seq_to_uint8,
        encode_validated_seqs_centered,
    )

    def _ref_wrap(s: str, a5: str, a3: str, max_len: int) -> np.ndarray:
        cleaned = validate_dna_sequence(s)
        full = f"{a5}{cleaned}{a3}"[:max_len]
        return BASE_LUT[np.frombuffer(full.encode("ascii", errors="replace"), dtype=np.uint8)]

    # Single sequence + short max_len (< len(adaptor_5p))
    for s in ("acgtNRY", "  AC\tGT\n", "ACGTé", "A" * 700):
        c_raw = encode_seq_to_uint8(s)
        assert c_raw.flags.writeable
        assert c_raw.dtype == np.uint8
        for mlen in (4, 7, 10, 600):
            got = encode_wrapped_seq_to_uint8(s, max_len=mlen)
            exp = _ref_wrap(s, ADAPTOR_5P, ADAPTOR_3P, mlen)
            assert got.flags.writeable
            assert np.array_equal(got, exp)

    # Empty batch
    empty = pad_codes_centered([], seq_len=64)
    assert empty.shape == (0, 64) and empty.dtype == np.uint8

    # Equal-length ASCII fast path (including short seq_len < adaptor_5p)
    eq_seqs = ["ACGT" * 20, "tgca" * 20, "NRYA" * 20]
    for slen in (4, 10, 64, 600):
        got_eq = pad_codes_centered(eq_seqs, seq_len=slen)
        got_val = encode_validated_seqs_centered(eq_seqs, seq_len=slen)
        assert np.array_equal(got_eq, got_val)
        for i, s in enumerate(eq_seqs):
            exp = _ref_wrap(s, ADAPTOR_5P, ADAPTOR_3P, slen)
            st = (slen - len(exp)) // 2
            row = np.full(slen, 4, dtype=np.uint8)
            row[st : st + len(exp)] = exp
            assert np.array_equal(got_eq[i], row)

    # Equal-length with whitespace or non-ASCII must fall back cleanly
    tricky = ["AC GT", "AC\u00a0T", "ACGTé"]
    got_tricky = pad_codes_centered(tricky, seq_len=32)
    for i, s in enumerate(tricky):
        exp = _ref_wrap(s, ADAPTOR_5P, ADAPTOR_3P, 32)
        st = (32 - len(exp)) // 2
        row = np.full(32, 4, dtype=np.uint8)
        row[st : st + len(exp)] = exp
        assert np.array_equal(got_tricky[i], row)


def test_codes_to_onehot_standard_and_custom_tables() -> None:
    from helixa.encoding import get_onehot_table

    rng = np.random.default_rng(123)
    codes_u8 = torch.from_numpy(rng.integers(0, 5, size=(16, 64), dtype=np.uint8))
    codes_i64 = codes_u8.long()
    ref = ONEHOT_TABLE_CPU[codes_i64].permute(0, 2, 1).contiguous()

    std_tbl = get_onehot_table(torch.device("cpu"))
    assert torch.equal(codes_to_onehot(codes_u8, ONEHOT_TABLE_CPU), ref)
    assert torch.equal(codes_to_onehot(codes_u8, std_tbl), ref)
    assert torch.equal(codes_to_onehot(codes_i64, std_tbl), ref)
    assert torch.equal(codes_to_onehot(codes_u8, ONEHOT_TABLE_CPU.clone()), ref)

    # Custom non-standard table must fall back to gather+permute
    custom = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    ref_custom = custom[codes_i64].permute(0, 2, 1).contiguous()
    assert torch.equal(codes_to_onehot(codes_u8, custom), ref_custom)


def test_write_fasta_large_plain_and_gz_roundtrip(tmp_path: Path) -> None:
    records = [(f"seq_{i}", "ACGT" * 50) for i in range(800)]
    for name, lw in (("out.fa", 80), ("out.fa.gz", 80), ("nowrap.fa", 0)):
        p = tmp_path / name
        write_fasta(records, p, line_width=lw)
        assert read_fasta(p) == records


def test_load_tsv_usecols_and_keyerror_messages(tmp_path: Path) -> None:
    tsv = tmp_path / "wide.tsv"
    pd.DataFrame(
        {
            "unused_a": ["x1", "x2", "x3", "x4", "x5"],
            "sequence": ["  AC GT ", "   \t ", "TGCA" * 10, "GGGG" * 10, np.nan],
            "unused_b": [10, 20, 30, 40, 50],
            "activity": [1.5, 2.0, float("nan"), 3.25, 4.0],
            "FEAT": ["P2", "P1", "P1", "P1", "P3"],
            "FEATsense": ["True", "False", "True", "false", "1"],
            "FEATtype": [0, 1, 2, "bad", 0],
        }
    ).to_csv(tsv, sep="\t", index=False)

    # Missing column error must still report ALL columns from the wide file
    with pytest.raises(KeyError, match="unused_a"):
        load_tsv_dataset(tsv, seq_col="missing_seq")
    with pytest.raises(KeyError, match="unused_b"):
        load_tsv_dataset(tsv, target_col="missing_target")

    b = load_tsv_dataset(
        tsv,
        seq_col="sequence",
        target_col="activity",
        feat_col="FEAT",
        sense_col="FEATsense",
        feat_type_col="FEATtype",
        seq_len=30,
    )
    assert len(b) == 2
    assert b.n_dropped_nonfinite == 1
    assert np.allclose(b.targets, [1.5, 3.25])
    assert b.feat_names == ["P1", "P2"]
    assert b.feat_ids is not None and b.feat_ids.tolist() == [1, 0]
    assert b.sense is not None and b.sense.tolist() == [1, 0]
    assert b.feat_type is not None and b.feat_type.tolist() == [0, -1]
    assert np.array_equal(
        b.seq_concat[b.offsets[0] : b.offsets[1]],
        encode_wrapped_seq_to_uint8("ACGT", max_len=30),
    )
    assert np.array_equal(
        b.seq_concat[b.offsets[1] : b.offsets[2]],
        encode_wrapped_seq_to_uint8("GGGG" * 10, max_len=30),
    )


def test_load_reference_chrom_codes_chunk_boundaries_and_crlf(tmp_path: Path) -> None:
    from helixa.data import _load_reference_chrom_codes
    from helixa.encoding import BASE_LUT

    # Includes CRLF, '>' inside header description, skipped contig, long unwrapped line, no EOF \n
    raw_fa = (
        b">chr1 desc with > symbol\r\n"
        b"ACGTacgt\r\n"
        b"NNggTT\n"
        b">chrSkip ignore me\n"
        b"CCCCCCCCCCCC\n"
        b">chrUnwrapped extra\n" + b"ACGTN" * 40 + b"\n"
        b">chrNoNewline\n"
        b"ttGGaaCC"
    )
    plain = tmp_path / "ref.fa"
    gz = tmp_path / "ref.fa.gz"
    plain.write_bytes(raw_fa)
    with gzip.open(gz, "wb") as fh:
        fh.write(raw_fa)

    expected = {
        "chr1": BASE_LUT[np.frombuffer(b"ACGTacgtNNggTT", dtype=np.uint8)],
        "chrUnwrapped": BASE_LUT[np.frombuffer(b"ACGTN" * 40, dtype=np.uint8)],
        "chrNoNewline": BASE_LUT[np.frombuffer(b"ttGGaaCC", dtype=np.uint8)],
    }
    for path in (plain, gz):
        for csize in (7, 13, 64, 1 << 16):
            got = _load_reference_chrom_codes(
                path,
                keep_chroms={"chr1", "chrUnwrapped", "chrNoNewline"},
                _chunk_size=csize,
            )
            assert set(got.keys()) == set(expected.keys())
            for k, exp_arr in expected.items():
                assert np.array_equal(got[k], exp_arr), f"Mismatch on {path.name} {k} chunk={csize}"


def test_load_bed_fasta_wide_columns_and_truncation_both_strands(tmp_path: Path) -> None:
    from helixa.encoding import reverse_complement

    fa = tmp_path / "ref.fa"
    c1 = "AACGTTGGCCAATTGGCCAACGTTACGTACGTAAAACCCCGGGGTTTT"  # 48 bp
    c2 = "TTTTTTTTCCCCCCCCGGGGGGGGAAAAAAAA"  # 32 bp
    write_fasta([("chr1", c1), ("chr2", c2)], fa)

    bed = tmp_path / "wide.bed"
    pd.DataFrame(
        {
            "chr": ["chr1", "chr1", "chr2", "chrMissing", "chr1"],
            "start": [0, 4, 2, 0, 40],
            "end": [40, 44, 20, 10, 99],
            "strand": ["+", "-", "-", "+", "+"],
            "extra_col": ["e0", "e1", "e2", "e3", "e4"],
            "Log2RPM_K562": [1.0, 2.0, 3.0, 4.0, 5.0],
            "FEAT": ["G2", "G1", "G2", "G3", "G4"],
            "FEATsense": ["+", "-", "1", "1", "1"],
            "FEATtype": [0, 1, 0, 0, 0],
        }
    ).to_csv(bed, sep="\t", index=False)

    with pytest.raises(KeyError, match="extra_col"):
        load_bed_fasta_dataset(bed, fa, target_col="no_such_col")

    b = load_bed_fasta_dataset(bed, fa, target_col="Log2RPM_K562", seq_len=30)
    assert len(b) == 3
    exp_seqs = [
        c1[0:40],
        reverse_complement(c1[4:44]),
        reverse_complement(c2[2:20]),
    ]
    for i, s in enumerate(exp_seqs):
        got_frag = b.seq_concat[b.offsets[i] : b.offsets[i + 1]]
        exp_frag = encode_wrapped_seq_to_uint8(s, max_len=30)
        assert np.array_equal(got_frag, exp_frag)


def test_onehot_matrix_to_csr_chunked_hdf5_all_zero_and_unsorted(tmp_path: Path) -> None:
    from helixa.data import _onehot_matrix_to_csr

    rng = np.random.default_rng(77)
    n_rows, length = 30, 50
    oh_cf = np.zeros((n_rows, 4, length), dtype=np.float32)
    for i in range(n_rows):
        if i in (0, 15):
            continue  # all-zero row
        st = int(rng.integers(0, 10))
        en = int(rng.integers(25, length))
        bases = rng.integers(0, 4, size=en - st)
        oh_cf[i, bases, np.arange(st, en)] = 1.0
        oh_cf[i, :, st + 3] = 0.25  # N base

    h5_p = tmp_path / "chunked.h5"
    with h5py.File(h5_p, "w") as fh:
        fh.create_dataset("X_cf", data=oh_cf, chunks=(7, 4, length), compression="gzip")
        fh.create_dataset(
            "X_cl", data=np.transpose(oh_cf, (0, 2, 1)), chunks=(7, length, 4), compression="gzip"
        )

    def _ref(arr: np.ndarray, idxs: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
        cf = arr.shape[1] == 4 and arr.shape[2] != 4
        parts: list[np.ndarray] = []
        for idx in idxs:
            m = arr[int(idx)].T if cf else arr[int(idx)]
            nz = np.flatnonzero(m.max(axis=1) > 0.5)
            if nz.size == 0:
                parts.append(np.empty(0, dtype=np.uint8))
                continue
            span = m[int(nz[0]) : int(nz[-1]) + 1]
            c = np.argmax(span, axis=1).astype(np.uint8)
            c[span.max(axis=1) <= 0.5] = 4
            parts.append(c[:seq_len])
        offs = np.zeros(len(parts) + 1, dtype=np.int64)
        offs[1:] = np.cumsum([len(p) for p in parts])
        cat = np.concatenate(parts) if offs[-1] > 0 else np.empty(0, dtype=np.uint8)
        return cat, offs

    with h5py.File(h5_p, "r") as fh:
        for key, raw in (("X_cf", oh_cf), ("X_cl", np.transpose(oh_cf, (0, 2, 1)))):
            for idxs in (
                np.array([0, 1, 5, 14, 15, 29], dtype=np.int64),
                np.array([29, 0, 15, 3, 3], dtype=np.int64),
                np.empty(0, dtype=np.int64),
            ):
                got_s, got_o = _onehot_matrix_to_csr(fh[key], idxs, seq_len=20)
                exp_s, exp_o = _ref(raw, idxs, seq_len=20)
                assert np.array_equal(got_o, exp_o)
                assert np.array_equal(got_s, exp_s)


def test_subset_bundle_concatenate_and_batched_dataset_index_view(tmp_path: Path) -> None:
    from helixa.data import concatenate_bundles, subset_bundle

    tsv = tmp_path / "b.tsv"
    pd.DataFrame(
        {
            "sequence": ["ACGT" * (5 + i) for i in range(12)],
            "activity": [float(i) * 0.5 for i in range(12)],
            "FEAT": [f"F{i % 3}" for i in range(12)],
            "FEATsense": [i % 2 == 0 for i in range(12)],
            "FEATtype": [0] * 12,
        }
    ).to_csv(tsv, sep="\t", index=False)
    full = load_tsv_dataset(
        tsv, feat_col="FEAT", sense_col="FEATsense", feat_type_col="FEATtype", seq_len=128
    )

    sub_idx = np.array([1, 4, 7, 9, 10, 11], dtype=np.int64)
    sub = subset_bundle(full, sub_idx)
    cat = concatenate_bundles([sub, subset_bundle(full, np.array([0, 2], dtype=np.int64))])
    assert len(cat) == 8

    # Index-view BatchedCSRFragmentDataset must match compacted subset_bundle bit-for-bit
    ds_sub = BatchedCSRFragmentDataset(
        sub.seq_concat,
        sub.offsets,
        sub.targets,
        batch_size=4,
        random_pad=True,
        shuffle=True,
        seed=9,
        seq_len=128,
    )
    ds_view = BatchedCSRFragmentDataset(
        full.seq_concat,
        full.offsets,
        sub.targets,
        batch_size=4,
        random_pad=True,
        shuffle=True,
        seed=9,
        seq_len=128,
        subset_indices=sub_idx,
    )
    assert len(ds_sub) == len(ds_view)
    for b_idx in range(len(ds_sub)):
        x_a, y_a = ds_sub[b_idx]
        x_b, y_b = ds_view[b_idx]
        assert torch.equal(x_a, x_b)
        assert torch.equal(y_a, y_b)

    ds_notgt = BatchedCSRFragmentDataset(
        full.seq_concat,
        full.offsets,
        full.targets,
        batch_size=4,
        random_pad=False,
        shuffle=False,
        seed=0,
        seq_len=128,
        return_targets=False,
    )
    x0, y0 = ds_notgt[0]
    assert x0.shape == (4, 128) and y0.numel() == 0
