"""DNA sequence encoding, FASTA I/O, and safe header utilities for Helixa.

Preserves exact sequence preprocessing parity with the GSE301246 K562 promoter
activity benchmark (5'/3' adaptors, 600 bp length cap, centered zero-padding).
"""

from __future__ import annotations

import gzip
import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

ADAPTOR_5P: str = "CAGTGAT"
ADAPTOR_3P: str = "CACGACG"
SEQ_LEN: int = 600

# ASCII lookup table: A/a -> 0, C/c -> 1, G/g -> 2, T/t -> 3, everything else (N/IUPAC/pad) -> 4
BASE_LUT: np.ndarray = np.full(256, 4, dtype=np.uint8)
for _ch, _idx in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
    BASE_LUT[ord(_ch)] = _idx
    BASE_LUT[ord(_ch.lower())] = _idx

RC_CODE_LUT: np.ndarray = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
_RC_TRANS = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")

# Code 4 maps strictly to [0, 0, 0, 0] (zero padding), never [0.25, 0.25, 0.25, 0.25].
ONEHOT_TABLE_CPU: torch.Tensor = torch.tensor(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ],
    dtype=torch.float32,
)

_UNSAFE_HEADER_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def sanitize_header(header: str, max_len: int = 120) -> str:
    """Convert an arbitrary FASTA header into a filesystem-safe, collision-resistant ID.

    Preserves a readable prefix and appends a short SHA-1 suffix whenever unsafe
    characters are replaced or the header is truncated, so distinct headers like
    ``prom/1`` and ``prom:1`` never collide on disk.
    """
    raw = header.strip()
    if not raw:
        return "seq"
    cleaned = _UNSAFE_HEADER_RE.sub("_", raw)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("._")
    if not cleaned:
        cleaned = "seq"
    needs_hash = (cleaned != raw) or (len(cleaned) > max_len)
    if needs_hash:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        prefix_limit = max(8, max_len - len(digest) - 1)
        cleaned = cleaned[:prefix_limit].rstrip("._") or "seq"
        return f"{cleaned}_{digest}"
    return cleaned


def validate_dna_sequence(seq: str) -> str:
    """Strip whitespace and validate that a DNA sequence string is non-empty."""
    cleaned = "".join(seq.split())
    if not cleaned:
        raise ValueError("DNA sequence is empty or contains only whitespace.")
    return cleaned


def reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence (non-ACGT characters become N)."""
    out_chars: list[str] = []
    comp = {"A": "T", "C": "G", "G": "C", "T": "A", "a": "t", "c": "g", "g": "c", "t": "a"}
    for ch in reversed(seq):
        out_chars.append(comp.get(ch, "N"))
    return "".join(out_chars)


def encode_seq_to_uint8(seq: str) -> np.ndarray:
    """Encode raw DNA string (no adaptors) into uint8 codes (0=A, 1=C, 2=G, 3=T, 4=other)."""
    cleaned = validate_dna_sequence(seq)
    return BASE_LUT[np.frombuffer(cleaned.encode("ascii", errors="replace"), dtype=np.uint8)].copy()


def encode_wrapped_seq_to_uint8(
    seq: str,
    adaptor_5p: str = ADAPTOR_5P,
    adaptor_3p: str = ADAPTOR_3P,
    max_len: int = SEQ_LEN,
) -> np.ndarray:
    """Wrap DNA sequence with 5'/3' adaptors, clip to ``max_len``, return uint8 codes (0..4)."""
    cleaned = validate_dna_sequence(seq)
    full = f"{adaptor_5p}{cleaned}{adaptor_3p}"
    if len(full) > max_len:
        full = full[:max_len]
    return BASE_LUT[np.frombuffer(full.encode("ascii", errors="replace"), dtype=np.uint8)].copy()


def pad_codes_centered(
    seqs: Sequence[str],
    seq_len: int = SEQ_LEN,
    adaptor_5p: str = ADAPTOR_5P,
    adaptor_3p: str = ADAPTOR_3P,
) -> np.ndarray:
    """Wrap and center-zero-pad sequences to ``(N, seq_len)`` uint8 codes (code 4 = zero pad)."""
    out = np.full((len(seqs), seq_len), 4, dtype=np.uint8)
    for i, s in enumerate(seqs):
        codes = encode_wrapped_seq_to_uint8(
            s, adaptor_5p=adaptor_5p, adaptor_3p=adaptor_3p, max_len=seq_len
        )
        n = int(codes.shape[0])
        st = (seq_len - n) // 2
        out[i, st : st + n] = codes
    return out


def codes_to_onehot(batch_codes: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Convert ``(B, L)`` uint8/long codes to ``(B, 4, L)`` float32 one-hot tensor."""
    return table[batch_codes.long()].permute(0, 2, 1).contiguous()


def read_fasta(path: Path | str) -> list[tuple[str, str]]:
    """Read sequences from a FASTA or gzipped FASTA file, preserving original headers verbatim."""
    fpath = Path(path)
    opener = gzip.open if fpath.suffix.lower() == ".gz" else open
    records: list[tuple[str, str]] = []
    cur_header: str | None = None
    chunks: list[str] = []

    with opener(fpath, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_header is not None:
                    records.append((cur_header, "".join(chunks)))
                cur_header = line[1:].strip()
                chunks = []
            else:
                if cur_header is None:
                    raise ValueError(
                        f"Malformed FASTA file '{fpath}': sequence line before first '>' header."
                    )
                chunks.append(line)

    if cur_header is not None:
        records.append((cur_header, "".join(chunks)))
    return records


def write_fasta(records: Sequence[tuple[str, str]], path: Path | str, line_width: int = 80) -> None:
    """Write ``(header, sequence)`` pairs to a FASTA or gzipped FASTA file."""
    fpath = Path(path)
    fpath.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if fpath.suffix.lower() == ".gz" else open

    with opener(fpath, "wt", encoding="utf-8") as fh:
        for header, seq in records:
            fh.write(f">{header}\n")
            if line_width > 0:
                for i in range(0, len(seq), line_width):
                    fh.write(f"{seq[i : i + line_width]}\n")
            else:
                fh.write(f"{seq}\n")
