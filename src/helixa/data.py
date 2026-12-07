"""Multi-format dataset loaders and CSR batched PyTorch Dataset for Helixa.

Supports:
- TSV / CSV (plain or .gz) with sequence + activity columns
- BED / BED.gz + reference FASTA / FASTA.gz (including GSE301246 v2_MH4 format)
- Pre-encoded CSR ``.npy`` directories (``{split}_seq.npy``, ``_offsets.npy``, ``_targets.npy``)
- PARM-style HDF5 files (one-hot tensors or string sequences)
"""

from __future__ import annotations

import gzip
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from helixa.encoding import (
    _BASE_BYTES_TABLE,
    ADAPTOR_3P,
    ADAPTOR_5P,
    RC_CODE_LUT,
    SEQ_LEN,
)

logger = logging.getLogger(__name__)

_EMPTY_TARGET_TENSOR: torch.Tensor = torch.empty(0, dtype=torch.float32)


@dataclass
class CSRDatasetBundle:
    """Compact CSR representation of variable-length encoded DNA fragments and targets."""

    seq_concat: np.ndarray
    offsets: np.ndarray
    targets: np.ndarray
    feat_ids: np.ndarray | None = None
    sense: np.ndarray | None = None
    feat_type: np.ndarray | None = None
    n_dropped_nonfinite: int = 0
    feat_names: list[str] | None = None

    def __len__(self) -> int:
        return int(self.targets.shape[0])


def concatenate_bundles(bundles: Sequence[CSRDatasetBundle]) -> CSRDatasetBundle:
    """Concatenate one or more ``CSRDatasetBundle`` instances into a single bundle."""
    if not bundles:
        raise ValueError("Cannot concatenate an empty sequence of CSRDatasetBundle objects.")
    if len(bundles) == 1:
        return bundles[0]

    total_rows = sum(len(b) for b in bundles)
    off_all = np.empty(total_rows + 1, dtype=np.int64)
    seq_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    base = 0
    pos = 0
    for b in bundles:
        n_b = len(b)
        seq_parts.append(b.seq_concat)
        if n_b > 0:
            np.add(b.offsets[:-1], base, out=off_all[pos : pos + n_b])
            pos += n_b
        tgt_parts.append(b.targets)
        base += int(b.seq_concat.shape[0])
    off_all[pos] = base

    seq_all = np.concatenate(seq_parts, axis=0)
    tgt_all = np.concatenate(tgt_parts, axis=0).astype(np.float32, copy=False)

    feat_ids: np.ndarray | None = None
    feat_names: list[str] | None = None
    if all(b.feat_ids is not None for b in bundles):
        if all(b.feat_names is not None for b in bundles):
            merged_names: list[str] = []
            name_to_id: dict[str, int] = {}
            remapped_parts: list[np.ndarray] = []
            for b in bundles:
                assert b.feat_ids is not None and b.feat_names is not None
                local_map = np.empty(len(b.feat_names), dtype=np.int32)
                for idx, name in enumerate(b.feat_names):
                    if name not in name_to_id:
                        name_to_id[name] = len(merged_names)
                        merged_names.append(name)
                    local_map[idx] = name_to_id[name]
                remapped_parts.append(local_map[b.feat_ids])
            feat_ids = np.concatenate(remapped_parts, axis=0)
            feat_names = merged_names
        else:
            offset_fid = 0
            shifted_parts: list[np.ndarray] = []
            for b in bundles:
                assert b.feat_ids is not None
                fids_i32 = b.feat_ids.astype(np.int32, copy=False)
                shifted_parts.append(fids_i32 if offset_fid == 0 else fids_i32 + offset_fid)
                if len(b.feat_ids) > 0:
                    offset_fid += int(b.feat_ids.max()) + 1
            feat_ids = np.concatenate(shifted_parts, axis=0)

    sense = (
        np.concatenate([b.sense for b in bundles if b.sense is not None], axis=0)
        if all(b.sense is not None for b in bundles)
        else None
    )
    feat_type = (
        np.concatenate([b.feat_type for b in bundles if b.feat_type is not None], axis=0)
        if all(b.feat_type is not None for b in bundles)
        else None
    )
    dropped = sum(b.n_dropped_nonfinite for b in bundles)
    return CSRDatasetBundle(
        seq_concat=seq_all,
        offsets=off_all,
        targets=tgt_all,
        feat_ids=feat_ids,
        sense=sense,
        feat_type=feat_type,
        n_dropped_nonfinite=dropped,
        feat_names=feat_names,
    )


def subset_bundle(bundle: CSRDatasetBundle, indices: np.ndarray) -> CSRDatasetBundle:
    """Slice a ``CSRDatasetBundle`` by integer index array, preserving CSR compaction."""
    idx = np.asarray(indices, dtype=np.int64)
    n = int(idx.shape[0])
    off0 = bundle.offsets[idx]
    off1 = bundle.offsets[idx + 1]
    lens = off1 - off0
    new_offsets = np.empty(n + 1, dtype=np.int64)
    new_offsets[0] = 0
    np.cumsum(lens, out=new_offsets[1:])
    new_seq = np.empty(int(new_offsets[-1]), dtype=np.uint8)
    src_seq = bundle.seq_concat

    chunk = 65536
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        for ln, d0, d1, s0, s1 in zip(
            lens[st:en].tolist(),
            new_offsets[st:en].tolist(),
            new_offsets[st + 1 : en + 1].tolist(),
            off0[st:en].tolist(),
            off1[st:en].tolist(),
            strict=True,
        ):
            if ln > 0:
                new_seq[d0:d1] = src_seq[s0:s1]

    # Fancy indexing by integer ndarray always allocates fresh contiguous arrays
    return CSRDatasetBundle(
        seq_concat=new_seq,
        offsets=new_offsets,
        targets=bundle.targets[idx].astype(np.float32, copy=False),
        feat_ids=bundle.feat_ids[idx] if bundle.feat_ids is not None else None,
        sense=bundle.sense[idx] if bundle.sense is not None else None,
        feat_type=bundle.feat_type[idx] if bundle.feat_type is not None else None,
        n_dropped_nonfinite=0,
        feat_names=list(bundle.feat_names) if bundle.feat_names is not None else None,
    )


class BatchedCSRFragmentDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Yields pre-collated ``(B, seq_len)`` uint8 zero-padded batches with minimal overhead."""

    def __init__(
        self,
        seq_concat: np.ndarray,
        offsets: np.ndarray,
        targets: np.ndarray,
        batch_size: int,
        random_pad: bool,
        shuffle: bool,
        seed: int,
        seq_len: int = SEQ_LEN,
        drop_last: bool = False,
        return_targets: bool = True,
        subset_indices: np.ndarray | None = None,
    ) -> None:
        self.seq_concat = seq_concat
        self.offsets = offsets
        self.targets = targets
        self.batch_size = int(batch_size)
        self.random_pad = bool(random_pad)
        self.seed = int(seed)
        self.seq_len = int(seq_len)
        self.return_targets = bool(return_targets)
        self.subset_indices = (
            np.asarray(subset_indices, dtype=np.int64) if subset_indices is not None else None
        )
        n = (
            int(self.subset_indices.shape[0])
            if self.subset_indices is not None
            else int(targets.shape[0])
        )
        if shuffle:
            rng = np.random.default_rng(self.seed)
            self.order = rng.permutation(n).astype(np.int64, copy=False)
        else:
            self.order = np.arange(n, dtype=np.int64)
        if drop_last:
            self.n_batches = n // self.batch_size
        else:
            self.n_batches = math.ceil(n / self.batch_size) if n > 0 else 0

    def __len__(self) -> int:
        return self.n_batches

    def __getitem__(self, batch_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        st = batch_idx * self.batch_size
        en = min(st + self.batch_size, int(self.order.shape[0]))
        local_idx = self.order[st:en]
        csr_idx = (
            self.subset_indices[local_idx] if self.subset_indices is not None else local_idx
        )
        bsz = int(local_idx.shape[0])

        off0 = self.offsets[csr_idx]
        off1 = self.offsets[csr_idx + 1]
        lens = np.minimum(off1 - off0, self.seq_len)

        codes = np.full((bsz, self.seq_len), 4, dtype=np.uint8)
        if self.random_pad:
            rng = np.random.default_rng(self.seed * 1_000_003 + batch_idx)
            max_starts = np.maximum(0, self.seq_len - lens)
            pad_starts = (rng.random(bsz) * (max_starts + 1)).astype(np.int64)
        else:
            pad_starts = (self.seq_len - lens) // 2

        seq_buf = self.seq_concat
        for j, (ln, ps, s0) in enumerate(
            zip(lens.tolist(), pad_starts.tolist(), off0.tolist(), strict=True)
        ):
            if ln > 0:
                codes[j, ps : ps + ln] = seq_buf[s0 : s0 + ln]

        if not self.return_targets:
            return torch.from_numpy(codes), _EMPTY_TARGET_TENSOR

        y = self.targets[local_idx]
        if y.dtype != np.float32:
            y = y.astype(np.float32)
        return torch.from_numpy(codes), torch.from_numpy(y)


def _pack_encoded_list(encoded: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    n = len(encoded)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    lens = np.fromiter((arr.shape[0] for arr in encoded), dtype=np.int64, count=n)
    np.cumsum(lens, out=offsets[1:])
    if offsets[-1] == 0:
        return np.empty(0, dtype=np.uint8), offsets
    seq_concat = np.concatenate(encoded, axis=0)
    if seq_concat.dtype != np.uint8:
        seq_concat = seq_concat.astype(np.uint8)
    return seq_concat, offsets


def _infer_sep(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return "," if name.endswith(".csv") else "\t"


def load_tsv_dataset(
    path: Path | str,
    seq_col: str = "sequence",
    target_col: str = "activity",
    feat_col: str | None = None,
    sense_col: str | None = None,
    feat_type_col: str | None = None,
    adaptor_5p: str = ADAPTOR_5P,
    adaptor_3p: str = ADAPTOR_3P,
    seq_len: int = SEQ_LEN,
    sep: str | None = None,
    max_rows: int | None = None,
) -> CSRDatasetBundle:
    """Load a TSV or CSV (plain or ``.gz``) dataset into a compact ``CSRDatasetBundle``."""
    fpath = Path(path)
    delimiter = sep if sep is not None else _infer_sep(fpath)
    headers = list(pd.read_csv(fpath, sep=delimiter, nrows=0).columns)

    if seq_col not in headers:
        raise KeyError(
            f"Sequence column '{seq_col}' not found in {fpath}. Available: {headers}"
        )
    if target_col not in headers:
        raise KeyError(
            f"Target column '{target_col}' not found in {fpath}. Available: {headers}"
        )

    header_set = set(headers)
    needed_cols = [seq_col, target_col]
    for opt_col in (feat_col, sense_col, feat_type_col):
        if opt_col is not None and opt_col in header_set:
            needed_cols.append(opt_col)
    usecols = list(dict.fromkeys(needed_cols))

    df = pd.read_csv(fpath, sep=delimiter, usecols=usecols, nrows=max_rows, low_memory=False)

    raw_targets = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(raw_targets)
    n_dropped_nonfinite = int((~finite_mask).sum())
    if n_dropped_nonfinite > 0:
        logger.warning(
            "Dropped %d rows with non-finite '%s' values from %s",
            n_dropped_nonfinite,
            target_col,
            fpath,
        )

    notna_mask = df[seq_col].notna().to_numpy(dtype=bool)
    cand_indices = np.flatnonzero(finite_mask & notna_mask)

    a5_bytes = adaptor_5p.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE)
    a3_bytes = adaptor_3p.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE)
    a5_len = len(a5_bytes)
    a3_len = len(a3_bytes)
    n_a5_cap = min(a5_len, max(0, seq_len))
    a5_prefix = a5_bytes[:n_a5_cap]
    rem_after_a5 = max(0, seq_len - n_a5_cap)

    seq_buf = bytearray()
    offsets_list: list[int] = [0]
    valid_indices_list: list[int] = []

    if cand_indices.size > 0:
        cand_seqs = df[seq_col].iloc[cand_indices].astype(str).tolist()
        for row_idx, raw_s in zip(cand_indices.tolist(), cand_seqs, strict=True):
            cleaned = "".join(raw_s.split())
            if not cleaned:
                continue
            valid_indices_list.append(row_idx)
            if seq_len > 0:
                if n_a5_cap > 0:
                    seq_buf.extend(a5_prefix)
                n_seq = min(len(cleaned), rem_after_a5)
                if n_seq > 0:
                    seq_buf.extend(
                        cleaned[:n_seq]
                        .encode("ascii", errors="replace")
                        .translate(_BASE_BYTES_TABLE)
                    )
                n_a3 = min(a3_len, rem_after_a5 - n_seq)
                if n_a3 > 0:
                    seq_buf.extend(a3_bytes[:n_a3])
            offsets_list.append(len(seq_buf))

    n_dropped_empty = int(finite_mask.sum()) - len(valid_indices_list)
    if n_dropped_empty > 0:
        logger.warning("Dropped %d rows with empty sequences from %s", n_dropped_empty, fpath)

    valid_idx = np.asarray(valid_indices_list, dtype=np.int64)
    targets = raw_targets[valid_idx].astype(np.float32)
    seq_concat = (
        np.frombuffer(seq_buf, dtype=np.uint8) if seq_buf else np.empty(0, dtype=np.uint8)
    )
    offsets = np.asarray(offsets_list, dtype=np.int64)

    feat_ids: np.ndarray | None = None
    feat_names: list[str] | None = None
    if feat_col is not None and feat_col in df.columns:
        cat = pd.Categorical(df[feat_col].iloc[valid_idx].astype(str))
        feat_ids = cat.codes.astype(np.int32)
        feat_names = [str(c) for c in cat.categories]

    sense: np.ndarray | None = None
    if sense_col is not None and sense_col in df.columns:
        col_str = df[sense_col].iloc[valid_idx].astype(str).str.strip().str.lower()
        sense = col_str.isin({"1", "true", "+", "sense"}).to_numpy(dtype=np.uint8)

    feat_type: np.ndarray | None = None
    if feat_type_col is not None and feat_type_col in df.columns:
        feat_type = (
            pd.to_numeric(df[feat_type_col].iloc[valid_idx], errors="coerce")
            .fillna(-1)
            .to_numpy(dtype=np.int8)
        )

    return CSRDatasetBundle(
        seq_concat=seq_concat,
        offsets=offsets,
        targets=targets,
        feat_ids=feat_ids,
        sense=sense,
        feat_type=feat_type,
        n_dropped_nonfinite=n_dropped_nonfinite,
        feat_names=feat_names,
    )


def _load_reference_chrom_codes(
    fasta_path: Path,
    keep_chroms: set[str] | None = None,
    *,
    _chunk_size: int = 16 << 20,
) -> dict[str, np.ndarray]:
    """Load reference FASTA (plain or .gz) chromosomes directly as compact uint8 arrays."""
    opener = gzip.open if fasta_path.suffix.lower() == ".gz" else open
    chrom_arrays: dict[str, np.ndarray] = {}
    cur_name: str | None = None
    cur_keep = False
    cur_buf = bytearray()
    header_buf = bytearray()
    in_header = False
    at_line_start = True

    def _flush_chrom() -> None:
        nonlocal cur_buf
        if cur_name is not None and cur_keep:
            chrom_arrays[cur_name] = (
                np.frombuffer(cur_buf, dtype=np.uint8) if cur_buf else np.empty(0, dtype=np.uint8)
            )
            cur_buf = bytearray()

    with opener(fasta_path, "rb") as fh:
        while True:
            chunk = fh.read(_chunk_size)
            if not chunk:
                break
            pos = 0
            n = len(chunk)
            while pos < n:
                if in_header:
                    nl = chunk.find(b"\n", pos)
                    if nl == -1:
                        header_buf.extend(chunk[pos:])
                        break
                    header_buf.extend(chunk[pos:nl])
                    parts = bytes(header_buf).strip().split()
                    cur_name = parts[0].decode("ascii", errors="replace") if parts else ""
                    cur_keep = keep_chroms is None or cur_name in keep_chroms
                    header_buf.clear()
                    in_header = False
                    at_line_start = True
                    pos = nl + 1
                else:
                    if at_line_start and chunk[pos] == 62:  # '>'
                        _flush_chrom()
                        in_header = True
                        at_line_start = False
                        pos += 1
                        continue
                    nxt = chunk.find(b"\n>", pos)
                    if nxt == -1:
                        if cur_name is not None and cur_keep:
                            cur_buf.extend(chunk[pos:].translate(_BASE_BYTES_TABLE, delete=b"\r\n"))
                        at_line_start = chunk[n - 1] == 10  # '\n'
                        break
                    if cur_name is not None and cur_keep:
                        cur_buf.extend(chunk[pos:nxt].translate(_BASE_BYTES_TABLE, delete=b"\r\n"))
                    _flush_chrom()
                    in_header = True
                    at_line_start = False
                    pos = nxt + 2

    if in_header:
        parts = bytes(header_buf).strip().split()
        cur_name = parts[0].decode("ascii", errors="replace") if parts else ""
        cur_keep = keep_chroms is None or cur_name in keep_chroms
    _flush_chrom()
    return chrom_arrays


def load_bed_fasta_dataset(
    bed_path: Path | str,
    fasta_path: Path | str,
    target_col: str = "Log2RPM_K562",
    adaptor_5p: str = ADAPTOR_5P,
    adaptor_3p: str = ADAPTOR_3P,
    seq_len: int = SEQ_LEN,
    max_rows: int | None = None,
) -> CSRDatasetBundle:
    """Load a BED/BED.gz table paired with a reference FASTA/FASTA.gz into a ``CSRDatasetBundle``.

    Filters rows with non-finite target values, missing chromosomes, or out-of-bounds
    coordinates, logging dropped counts cleanly.
    """
    bpath = Path(bed_path)
    fpath = Path(fasta_path)
    headers = list(pd.read_csv(bpath, sep="\t", nrows=0).columns)

    chr_col = "chr" if "chr" in headers else ("chrom" if "chrom" in headers else None)
    if chr_col is None or "start" not in headers or "end" not in headers:
        raise KeyError(
            f"BED file {bpath} must contain 'chr'/'chrom', 'start', and 'end'. Found: {headers}"
        )
    if target_col not in headers:
        raise KeyError(f"Target column '{target_col}' not found in {bpath}. Found: {headers}")

    header_set = set(headers)
    needed_cols = [chr_col, "start", "end", target_col]
    for opt_col in ("strand", "FEAT", "FEATsense", "FEATtype"):
        if opt_col in header_set:
            needed_cols.append(opt_col)
    usecols = list(dict.fromkeys(needed_cols))

    df = pd.read_csv(bpath, sep="\t", usecols=usecols, nrows=max_rows, low_memory=False)

    chroms_arr = df[chr_col].astype(str).to_numpy()
    u_chroms, chrom_inv = np.unique(chroms_arr, return_inverse=True)
    needed_chroms = set(u_chroms.tolist())
    chrom_codes = _load_reference_chrom_codes(fpath, keep_chroms=needed_chroms)

    raw_targets = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(raw_targets)
    n_dropped_nonfinite = int((~finite_mask).sum())

    starts_arr = pd.to_numeric(df["start"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    ends_arr = pd.to_numeric(df["end"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)

    u_in = np.array([c in chrom_codes for c in u_chroms], dtype=bool)
    u_lens = np.array(
        [int(chrom_codes[c].shape[0]) if c in chrom_codes else 0 for c in u_chroms], dtype=np.int64
    )
    in_chrom = u_in[chrom_inv]
    c_lens = u_lens[chrom_inv]
    in_bounds = (starts_arr >= 0) & (ends_arr > starts_arr) & (ends_arr <= c_lens)

    n_missing_chrom = int((finite_mask & ~in_chrom).sum())
    n_oob = int((finite_mask & in_chrom & ~in_bounds).sum())
    if n_dropped_nonfinite > 0 or n_missing_chrom > 0 or n_oob > 0:
        logger.warning(
            "Filtered BED %s: %d non-finite targets, %d missing chroms, %d out-of-bounds",
            bpath,
            n_dropped_nonfinite,
            n_missing_chrom,
            n_oob,
        )

    valid_idx = np.flatnonzero(finite_mask & in_chrom & in_bounds)
    targets = raw_targets[valid_idx].astype(np.float32)

    n = int(valid_idx.shape[0])
    v_chrom_inv = chrom_inv[valid_idx]
    v_starts = starts_arr[valid_idx]
    v_ends = ends_arr[valid_idx]
    v_is_minus = (
        (df["strand"].iloc[valid_idx].astype(str).to_numpy() == "-")
        if "strand" in df.columns
        else np.zeros(n, dtype=bool)
    )

    a5_codes = np.frombuffer(
        adaptor_5p.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE), dtype=np.uint8
    )
    a3_codes = np.frombuffer(
        adaptor_3p.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE), dtype=np.uint8
    )
    a5_len = int(a5_codes.shape[0])
    a3_len = int(a3_codes.shape[0])

    frag_lens = np.minimum(v_ends - v_starts, seq_len)
    wrapped_lens = np.minimum(frag_lens + a5_len + a3_len, seq_len)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(wrapped_lens, out=offsets[1:])
    seq_concat = np.empty(int(offsets[-1]), dtype=np.uint8)

    if n > 0:
        order = np.argsort(v_chrom_inv, kind="mergesort")
        sorted_cids = v_chrom_inv[order]
        boundaries = np.flatnonzero(np.diff(sorted_cids)) + 1
        group_starts = np.concatenate(([0], boundaries))
        group_ends = np.concatenate((boundaries, [n]))

        for gs, ge in zip(group_starts.tolist(), group_ends.tolist(), strict=True):
            rows = order[gs:ge]
            cname = str(u_chroms[int(sorted_cids[gs])])
            ch_arr = chrom_codes[cname]
            clen = int(ch_arr.shape[0])
            row_minus = v_is_minus[rows]
            rc_arr = RC_CODE_LUT[ch_arr[::-1]] if bool(np.any(row_minus)) else None

            for st_g, en_g, out_st, out_end, is_m in zip(
                v_starts[rows].tolist(),
                v_ends[rows].tolist(),
                offsets[rows].tolist(),
                offsets[rows + 1].tolist(),
                row_minus.tolist(),
                strict=True,
            ):
                wlen = out_end - out_st
                pos = out_st
                n_a5 = min(a5_len, wlen)
                if n_a5 > 0:
                    seq_concat[pos : pos + n_a5] = a5_codes[:n_a5]
                    pos += n_a5
                rem = out_end - pos
                frag_len = en_g - st_g
                n_frag = min(frag_len, rem)
                if n_frag > 0:
                    if is_m:
                        assert rc_arr is not None
                        rc_st = clen - en_g
                        seq_concat[pos : pos + n_frag] = rc_arr[rc_st : rc_st + n_frag]
                    else:
                        seq_concat[pos : pos + n_frag] = ch_arr[st_g : st_g + n_frag]
                    pos += n_frag
                rem = out_end - pos
                if rem > 0:
                    seq_concat[pos : pos + rem] = a3_codes[:rem]
            del rc_arr

    feat_ids: np.ndarray | None = None
    feat_names: list[str] | None = None
    if "FEAT" in df.columns:
        cat = pd.Categorical(df["FEAT"].iloc[valid_idx].astype(str))
        feat_ids = cat.codes.astype(np.int32)
        feat_names = [str(c) for c in cat.categories]

    sense: np.ndarray | None = None
    if "FEATsense" in df.columns:
        s_str = df["FEATsense"].iloc[valid_idx].astype(str).str.strip().str.lower()
        sense = s_str.isin({"true", "1", "+", "sense"}).to_numpy(dtype=np.uint8)

    feat_type: np.ndarray | None = None
    if "FEATtype" in df.columns:
        feat_type = (
            pd.to_numeric(df["FEATtype"].iloc[valid_idx], errors="coerce")
            .fillna(-1)
            .to_numpy(dtype=np.int8)
        )

    return CSRDatasetBundle(
        seq_concat=seq_concat,
        offsets=offsets,
        targets=targets,
        feat_ids=feat_ids,
        sense=sense,
        feat_type=feat_type,
        n_dropped_nonfinite=n_dropped_nonfinite,
        feat_names=feat_names,
    )


def load_csr_dir(data_dir: Path | str, split_names: Sequence[str]) -> CSRDatasetBundle:
    """Load one or more pre-encoded CSR splits from ``data_dir``."""
    ddir = Path(data_dir)
    if not split_names:
        raise ValueError("split_names must contain at least one split name (e.g. ['fold0']).")
    bundles: list[CSRDatasetBundle] = []
    for name in split_names:
        seq = np.load(ddir / f"{name}_seq.npy")
        off = np.load(ddir / f"{name}_offsets.npy")
        tgt = np.load(ddir / f"{name}_targets.npy").astype(np.float32, copy=False)

        fid_p = ddir / f"{name}_feat_ids.npy"
        sense_p = ddir / f"{name}_sense.npy"
        ftype_p = ddir / f"{name}_feattype.npy"
        fnames_p = ddir / f"{name}_feat_names.json"

        feat_ids = np.load(fid_p) if fid_p.exists() else None
        sense = np.load(sense_p) if sense_p.exists() else None
        feat_type = np.load(ftype_p) if ftype_p.exists() else None
        feat_names = json.loads(fnames_p.read_text(encoding="utf-8")) if fnames_p.exists() else None

        b = CSRDatasetBundle(
            seq_concat=seq,
            offsets=off,
            targets=tgt,
            feat_ids=feat_ids,
            sense=sense,
            feat_type=feat_type,
            n_dropped_nonfinite=0,
            feat_names=feat_names,
        )
        finite = np.isfinite(tgt)
        n_bad = int((~finite).sum())
        if n_bad > 0:
            logger.warning("Filtered %d non-finite targets from CSR split '%s'", n_bad, name)
            b = subset_bundle(b, np.flatnonzero(finite))
            b.n_dropped_nonfinite = n_bad
        bundles.append(b)
    return concatenate_bundles(bundles)


def _find_h5_key(fh: h5py.File, candidates: Sequence[str]) -> str | None:
    keys = [str(k) for k in fh.keys()]
    lower_map = {k.lower(): k for k in keys}
    for cand in candidates:
        if cand in fh:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _onehot_matrix_to_csr(
    arr: np.ndarray | h5py.Dataset, valid_indices: np.ndarray, seq_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one-hot tensor ``(N, 4, L)`` or ``(N, L, 4)`` into compact CSR uint8 arrays."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D one-hot tensor in HDF5, got shape {arr.shape}")
    channels_first = arr.shape[1] == 4 and arr.shape[2] != 4
    if not channels_first and arr.shape[2] != 4:
        if arr.shape[1] == 4:
            channels_first = True
        else:
            raise ValueError(
                f"Could not locate 4-channel DNA axis in HDF5 tensor shape {arr.shape}"
            )

    v_idx = np.asarray(valid_indices, dtype=np.int64)
    n_valid = int(v_idx.shape[0])
    if n_valid == 0:
        return np.empty(0, dtype=np.uint8), np.zeros(1, dtype=np.int64)

    is_strictly_sorted = n_valid <= 1 or bool(np.all(v_idx[1:] > v_idx[:-1]))
    if not is_strictly_sorted:
        u_idx, inv = np.unique(v_idx, return_inverse=True)
        u_seq, u_off = _onehot_matrix_to_csr(arr, u_idx, seq_len=seq_len)
        dummy_bundle = CSRDatasetBundle(
            seq_concat=u_seq,
            offsets=u_off,
            targets=np.empty(u_idx.shape[0], dtype=np.float32),
        )
        reordered = subset_bundle(dummy_bundle, inv)
        return reordered.seq_concat, reordered.offsets

    n_total = int(arr.shape[0])
    chunks = getattr(arr, "chunks", None)
    chunk0 = int(chunks[0]) if chunks and chunks[0] else 1024
    slab_rows = max(1024, chunk0)
    seq_axis_len = int(arr.shape[2] if channels_first else arr.shape[1])
    cols = np.arange(seq_axis_len, dtype=np.int64)[None, :]

    seq_parts: list[np.ndarray] = []
    offsets = np.empty(n_valid + 1, dtype=np.int64)
    offsets[0] = 0
    out_pos = 0
    cum_len = 0

    for st in range(0, n_total, slab_rows):
        en = min(st + slab_rows, n_total)
        lo = int(np.searchsorted(v_idx, st, side="left"))
        hi = int(np.searchsorted(v_idx, en, side="left"))
        if lo == hi:
            continue
        local = v_idx[lo:hi]
        r0 = int(local[0])
        r1 = int(local[-1]) + 1
        raw_slab = np.asarray(arr[r0:r1], dtype=np.float32)
        if local.shape[0] != (r1 - r0):
            raw_slab = raw_slab[local - r0]
        slab = np.transpose(raw_slab, (0, 2, 1)) if channels_first else raw_slab  # (B, L, 4)

        mask = slab.max(axis=2) > 0.5
        has_any = mask.any(axis=1)
        s0 = mask.argmax(axis=1)
        s1 = seq_axis_len - mask[:, ::-1].argmax(axis=1)
        span_lens = np.where(has_any, np.minimum(s1 - s0, seq_len), 0)

        codes_slab = np.argmax(slab, axis=2).astype(np.uint8)
        codes_slab[~mask] = 4

        keep_grid = (cols >= s0[:, None]) & (cols < (s0 + span_lens)[:, None])
        packed = codes_slab[keep_grid]
        if packed.size > 0:
            seq_parts.append(packed)

        b_cnt = local.shape[0]
        np.cumsum(span_lens, out=offsets[out_pos + 1 : out_pos + 1 + b_cnt])
        offsets[out_pos + 1 : out_pos + 1 + b_cnt] += cum_len
        cum_len = int(offsets[out_pos + b_cnt])
        out_pos += b_cnt

    seq_concat = np.concatenate(seq_parts, axis=0) if seq_parts else np.empty(0, dtype=np.uint8)
    return seq_concat, offsets


def load_parm_hdf5(
    paths: Sequence[Path | str],
    cell_type: str | None = None,
    adaptor_5p: str = ADAPTOR_5P,
    adaptor_3p: str = ADAPTOR_3P,
    seq_len: int = SEQ_LEN,
) -> CSRDatasetBundle:
    """Load one or more PARM-style HDF5 files containing one-hot tensors or DNA strings."""
    if not paths:
        raise ValueError("paths must contain at least one HDF5 file path.")
    a5_bytes = adaptor_5p.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE)
    a3_bytes = adaptor_3p.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE)
    n_a5_cap = min(len(a5_bytes), max(0, seq_len))
    a5_prefix = a5_bytes[:n_a5_cap]
    rem_after_a5 = max(0, seq_len - n_a5_cap)
    a3_len = len(a3_bytes)

    bundles: list[CSRDatasetBundle] = []
    for raw_p in paths:
        hpath = Path(raw_p)
        with h5py.File(hpath, "r") as fh:
            x_key = _find_h5_key(
                fh, ("X", "onehot", "one_hot", "sequences", "seqs", "sequence", "data")
            )
            if x_key is None:
                raise KeyError(
                    f"Could not find sequence dataset in {hpath}. Keys: {list(fh.keys())}"
                )

            y_candidates: list[str] = []
            if cell_type:
                y_candidates.extend([cell_type, f"Log2RPM_{cell_type}", f"y_{cell_type}"])
            y_candidates.extend(["y", "activity", "targets", "target", "labels", "label", "K562"])
            y_key = _find_h5_key(fh, y_candidates)
            if y_key is None:
                raise KeyError(
                    f"Could not find target dataset (cell_type={cell_type!r}) in {hpath}. "
                    f"Keys: {list(fh.keys())}"
                )

            y_raw = np.asarray(fh[y_key][:], dtype=np.float64).reshape(-1)
            finite = np.isfinite(y_raw)
            n_bad = int((~finite).sum())
            if n_bad > 0:
                logger.warning(
                    "Dropped %d non-finite targets from HDF5 %s (key='%s')", n_bad, hpath, y_key
                )
            valid_idx = np.flatnonzero(finite)
            targets = y_raw[valid_idx].astype(np.float32)

            x_ds = fh[x_key]
            if x_ds.ndim == 3:
                seq_concat, offsets = _onehot_matrix_to_csr(x_ds, valid_idx, seq_len=seq_len)
            elif x_ds.ndim == 1:
                seq_buf = bytearray()
                offsets_list: list[int] = [0]
                n_total = int(x_ds.shape[0])
                slab_rows = 4096
                for st in range(0, n_total, slab_rows):
                    en = min(st + slab_rows, n_total)
                    lo = int(np.searchsorted(valid_idx, st, side="left"))
                    hi = int(np.searchsorted(valid_idx, en, side="left"))
                    if lo == hi:
                        continue
                    local = valid_idx[lo:hi]
                    r0 = int(local[0])
                    r1 = int(local[-1]) + 1
                    raw_slab = x_ds[r0:r1]
                    items = raw_slab if local.shape[0] == (r1 - r0) else raw_slab[local - r0]
                    for item in items:
                        text = (
                            item.decode("utf-8")
                            if isinstance(item, (bytes, np.bytes_))
                            else str(item)
                        )
                        cleaned = "".join(text.split())
                        if not cleaned:
                            raise ValueError("DNA sequence is empty or contains only whitespace.")
                        if seq_len > 0:
                            if n_a5_cap > 0:
                                seq_buf.extend(a5_prefix)
                            n_seq = min(len(cleaned), rem_after_a5)
                            if n_seq > 0:
                                seq_buf.extend(
                                    cleaned[:n_seq]
                                    .encode("ascii", errors="replace")
                                    .translate(_BASE_BYTES_TABLE)
                                )
                            n_a3 = min(a3_len, rem_after_a5 - n_seq)
                            if n_a3 > 0:
                                seq_buf.extend(a3_bytes[:n_a3])
                        offsets_list.append(len(seq_buf))
                seq_concat = (
                    np.frombuffer(seq_buf, dtype=np.uint8)
                    if seq_buf
                    else np.empty(0, dtype=np.uint8)
                )
                offsets = np.asarray(offsets_list, dtype=np.int64)
            else:
                raise ValueError(
                    f"Unsupported HDF5 sequence dataset shape {x_ds.shape} for key '{x_key}'"
                )

            bundles.append(
                CSRDatasetBundle(
                    seq_concat=seq_concat,
                    offsets=offsets,
                    targets=targets,
                    n_dropped_nonfinite=n_bad,
                )
            )
    return concatenate_bundles(bundles)


def _infer_format(path: Path) -> Literal["tsv", "csv", "bed", "csr", "hdf5"]:
    if path.is_dir():
        return "csr"
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    if name.endswith((".h5", ".hdf5")):
        return "hdf5"
    if name.endswith(".bed"):
        return "bed"
    if name.endswith(".csv"):
        return "csv"
    return "tsv"


def load_dataset(
    paths: Sequence[Path | str],
    fmt: Literal["auto", "tsv", "csv", "bed", "csr", "hdf5"] = "auto",
    *,
    seq_col: str = "sequence",
    target_col: str = "activity",
    feat_col: str | None = None,
    sense_col: str | None = None,
    feat_type_col: str | None = None,
    reference_fasta: Path | str | None = None,
    split_names: Sequence[str] | None = None,
    cell_type: str | None = None,
    adaptor_5p: str = ADAPTOR_5P,
    adaptor_3p: str = ADAPTOR_3P,
    seq_len: int = SEQ_LEN,
    max_rows: int | None = None,
) -> CSRDatasetBundle:
    """Unified multi-format loader for TSV, CSV, BED+FASTA, CSR dirs, and PARM HDF5 files."""
    if not paths:
        raise ValueError("paths must contain at least one dataset path.")
    resolved_paths = [Path(p) for p in paths]
    eff_fmt = _infer_format(resolved_paths[0]) if fmt == "auto" else fmt

    if eff_fmt == "hdf5":
        return load_parm_hdf5(
            resolved_paths,
            cell_type=cell_type,
            adaptor_5p=adaptor_5p,
            adaptor_3p=adaptor_3p,
            seq_len=seq_len,
        )
    if eff_fmt == "csr":
        if len(resolved_paths) != 1:
            raise ValueError("CSR format expects a single directory path paired with split_names.")
        ddir = resolved_paths[0]
        if split_names is None:
            found = sorted(p.name[: -len("_targets.npy")] for p in ddir.glob("*_targets.npy"))
            if not found:
                raise FileNotFoundError(f"No '*_targets.npy' CSR splits found in {ddir}")
            splits: Sequence[str] = found
        else:
            splits = split_names
        return load_csr_dir(ddir, splits)
    if eff_fmt == "bed":
        if reference_fasta is None:
            raise ValueError("BED format requires reference_fasta to extract fragment sequences.")
        bed_target = (
            target_col
            if target_col != "activity"
            else (f"Log2RPM_{cell_type}" if cell_type else "Log2RPM_K562")
        )
        bundles = [
            load_bed_fasta_dataset(
                p,
                reference_fasta,
                target_col=bed_target,
                adaptor_5p=adaptor_5p,
                adaptor_3p=adaptor_3p,
                seq_len=seq_len,
                max_rows=max_rows,
            )
            for p in resolved_paths
        ]
        return concatenate_bundles(bundles)

    sep = "," if eff_fmt == "csv" else "\t"
    bundles = [
        load_tsv_dataset(
            p,
            seq_col=seq_col,
            target_col=target_col,
            feat_col=feat_col,
            sense_col=sense_col,
            feat_type_col=feat_type_col,
            adaptor_5p=adaptor_5p,
            adaptor_3p=adaptor_3p,
            seq_len=seq_len,
            sep=sep,
            max_rows=max_rows,
        )
        for p in resolved_paths
    ]
    return concatenate_bundles(bundles)
