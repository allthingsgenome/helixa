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
