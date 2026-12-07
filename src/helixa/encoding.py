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

from helixa._constants import ADAPTOR_3P, ADAPTOR_5P, SEQ_LEN

# ASCII lookup table: A/a -> 0, C/c -> 1, G/g -> 2, T/t -> 3, everything else (N/IUPAC/pad) -> 4
BASE_LUT: np.ndarray = np.full(256, 4, dtype=np.uint8)
for _ch, _idx in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
    BASE_LUT[ord(_ch)] = _idx
    BASE_LUT[ord(_ch.lower())] = _idx

# Precomputed 256-byte translation tables for C-level bytes.translate fast paths
_BASE_BYTES_TABLE: bytes = BASE_LUT.tobytes()

_rc_arr = bytearray([ord("N")] * 256)
for _src, _dst in (
    ("A", "T"),
    ("C", "G"),
    ("G", "C"),
    ("T", "A"),
    ("a", "t"),
    ("c", "g"),
    ("g", "c"),
    ("t", "a"),
):
    _rc_arr[ord(_src)] = ord(_dst)
_RC_BYTES_TABLE: bytes = bytes(_rc_arr)

RC_CODE_LUT: np.ndarray = np.array([3, 2, 1, 0, 4], dtype=np.uint8)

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

_STD_ONEHOT_TABLES: dict[torch.device, torch.Tensor] = {torch.device("cpu"): ONEHOT_TABLE_CPU}
_ONEHOT_BASES_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

_UNSAFE_HEADER_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def get_onehot_table(device: torch.device) -> torch.Tensor:
    """Return a cached standard DNA one-hot lookup table on ``device``."""
    tbl = _STD_ONEHOT_TABLES.get(device)
    if tbl is None:
        tbl = ONEHOT_TABLE_CPU.to(device)
        _STD_ONEHOT_TABLES[device] = tbl
    return tbl


def _get_onehot_bases(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    bases = _ONEHOT_BASES_CACHE.get(key)
    if bases is None:
        bases = torch.arange(4, device=device, dtype=dtype).view(1, 4, 1)
        _ONEHOT_BASES_CACHE[key] = bases
    return bases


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
    return seq.encode("ascii", errors="replace").translate(_RC_BYTES_TABLE)[::-1].decode("ascii")


def _encode_ascii_bytes_readonly(text: str) -> np.ndarray:
    translated = text.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE)
    return np.frombuffer(translated, dtype=np.uint8)


def encode_seq_to_uint8(seq: str) -> np.ndarray:
    """Encode raw DNA string (no adaptors) into uint8 codes (0=A, 1=C, 2=G, 3=T, 4=other)."""
    cleaned = validate_dna_sequence(seq)
    return _encode_ascii_bytes_readonly(cleaned).copy()


def encode_wrapped_seq_to_uint8(
    seq: str,
    adaptor_5p: str = ADAPTOR_5P,
    adaptor_3p: str = ADAPTOR_3P,
    max_len: int = SEQ_LEN,
) -> np.ndarray:
    """Wrap DNA sequence with 5'/3' adaptors, clip to ``max_len``, return uint8 codes (0..4)."""
    cleaned = validate_dna_sequence(seq)
    if max_len <= 0:
        return np.empty(0, dtype=np.uint8)
    a5_len = len(adaptor_5p)
    n_a5 = min(a5_len, max_len)
    rem1 = max_len - n_a5
    n_seq = min(len(cleaned), rem1)
    rem2 = rem1 - n_seq
    n_a3 = min(len(adaptor_3p), rem2)

    if n_a5 == a5_len and n_seq == len(cleaned) and n_a3 == len(adaptor_3p):
        full = f"{adaptor_5p}{cleaned}{adaptor_3p}"
    else:
        full = f"{adaptor_5p[:n_a5]}{cleaned[:n_seq]}{adaptor_3p[:n_a3]}"
    return _encode_ascii_bytes_readonly(full).copy()


def encode_validated_seqs_centered(
    seqs: Sequence[str],
    seq_len: int = SEQ_LEN,
    adaptor_5p: str = ADAPTOR_5P,
    adaptor_3p: str = ADAPTOR_3P,
) -> np.ndarray:
    """Encode pre-validated (non-empty, whitespace-free) DNA strings into ``(N, seq_len)`` uint8."""
    n_seqs = len(seqs)
    out = np.full((n_seqs, seq_len), 4, dtype=np.uint8)
    if n_seqs == 0 or seq_len <= 0:
        return out

    a5_codes = _encode_ascii_bytes_readonly(adaptor_5p)
    a3_codes = _encode_ascii_bytes_readonly(adaptor_3p)
    a5_len = int(a5_codes.shape[0])
    a3_len = int(a3_codes.shape[0])

    first_len = len(seqs[0])
    if first_len > 0 and all(len(s) == first_len for s in seqs):
        joined = "".join(seqs)
        if joined.isascii():
            wlen = min(a5_len + first_len + a3_len, seq_len)
            st = (seq_len - wlen) // 2
            n_a5 = min(a5_len, wlen)
            n_seq = min(first_len, wlen - n_a5)
            n_a3 = min(a3_len, wlen - n_a5 - n_seq)
            pos = st
            if n_a5 > 0:
                out[:, pos : pos + n_a5] = a5_codes[:n_a5]
                pos += n_a5
            if n_seq > 0:
                translated = joined.encode("ascii").translate(_BASE_BYTES_TABLE)
                mat = np.frombuffer(translated, dtype=np.uint8).reshape(n_seqs, first_len)
                out[:, pos : pos + n_seq] = mat[:, :n_seq]
                pos += n_seq
            if n_a3 > 0:
                out[:, pos : pos + n_a3] = a3_codes[:n_a3]
            return out

    for i, cleaned in enumerate(seqs):
        c_len = len(cleaned)
        wlen = min(a5_len + c_len + a3_len, seq_len)
        st = (seq_len - wlen) // 2
        n_a5 = min(a5_len, wlen)
        n_seq = min(c_len, wlen - n_a5)
        n_a3 = min(a3_len, wlen - n_a5 - n_seq)
        pos = st
        if n_a5 > 0:
            out[i, pos : pos + n_a5] = a5_codes[:n_a5]
            pos += n_a5
        if n_seq > 0:
            out[i, pos : pos + n_seq] = _encode_ascii_bytes_readonly(cleaned[:n_seq])
            pos += n_seq
        if n_a3 > 0:
            out[i, pos : pos + n_a3] = a3_codes[:n_a3]
    return out


def pad_codes_centered(
    seqs: Sequence[str],
    seq_len: int = SEQ_LEN,
    adaptor_5p: str = ADAPTOR_5P,
    adaptor_3p: str = ADAPTOR_3P,
) -> np.ndarray:
    """Wrap and center-zero-pad sequences to ``(N, seq_len)`` uint8 codes (code 4 = zero pad)."""
    n_seqs = len(seqs)
    if n_seqs == 0:
        return np.full((0, seq_len), 4, dtype=np.uint8)

    first_len = len(seqs[0])
    if first_len > 0 and all(len(s) == first_len for s in seqs):
        joined = "".join(seqs)
        if joined.isascii() and len("".join(joined.split())) == n_seqs * first_len:
            out = np.full((n_seqs, seq_len), 4, dtype=np.uint8)
            if seq_len <= 0:
                return out
            a5_codes = _encode_ascii_bytes_readonly(adaptor_5p)
            a3_codes = _encode_ascii_bytes_readonly(adaptor_3p)
            a5_len = int(a5_codes.shape[0])
            a3_len = int(a3_codes.shape[0])
            wlen = min(a5_len + first_len + a3_len, seq_len)
            st = (seq_len - wlen) // 2
            n_a5 = min(a5_len, wlen)
            n_seq = min(first_len, wlen - n_a5)
            n_a3 = min(a3_len, wlen - n_a5 - n_seq)
            pos = st
            if n_a5 > 0:
                out[:, pos : pos + n_a5] = a5_codes[:n_a5]
                pos += n_a5
            if n_seq > 0:
                translated = joined.encode("ascii").translate(_BASE_BYTES_TABLE)
                mat = np.frombuffer(translated, dtype=np.uint8).reshape(n_seqs, first_len)
                out[:, pos : pos + n_seq] = mat[:, :n_seq]
                pos += n_seq
            if n_a3 > 0:
                out[:, pos : pos + n_a3] = a3_codes[:n_a3]
            return out

    cleaned_seqs = [validate_dna_sequence(s) for s in seqs]
    return encode_validated_seqs_centered(
        cleaned_seqs, seq_len=seq_len, adaptor_5p=adaptor_5p, adaptor_3p=adaptor_3p
    )


def codes_to_onehot(batch_codes: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Convert ``(B, L)`` uint8/long codes to ``(B, 4, L)`` float32 one-hot tensor."""
    is_standard = (
        table is ONEHOT_TABLE_CPU
        or table is _STD_ONEHOT_TABLES.get(table.device)
        or (
            table.device.type == "cpu"
            and table.shape == (5, 4)
            and table.dtype == ONEHOT_TABLE_CPU.dtype
            and torch.equal(table, ONEHOT_TABLE_CPU)
        )
    )
    if is_standard:
        bases = _get_onehot_bases(batch_codes.device, batch_codes.dtype)
        return (batch_codes.unsqueeze(1) == bases).to(dtype=table.dtype)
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
    is_gz = fpath.suffix.lower() == ".gz"

    buf: list[str] = []
    flush_lines = 4096
    with (
        gzip.open(fpath, "wt", encoding="utf-8")
        if is_gz
        else open(fpath, "w", encoding="utf-8", buffering=1 << 20)
    ) as fh:
        for header, seq in records:
            buf.append(f">{header}\n")
            if line_width > 0:
                for i in range(0, len(seq), line_width):
                    buf.append(f"{seq[i : i + line_width]}\n")
            else:
                buf.append(f"{seq}\n")
            if len(buf) >= flush_lines:
                fh.write("".join(buf))
                buf.clear()
        if buf:
            fh.write("".join(buf))
