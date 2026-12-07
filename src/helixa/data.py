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
    ADAPTOR_3P,
    ADAPTOR_5P,
    BASE_LUT,
    RC_CODE_LUT,
    SEQ_LEN,
    encode_wrapped_seq_to_uint8,
)

logger = logging.getLogger(__name__)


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

    seq_parts: list[np.ndarray] = []
    off_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    base = 0
    for b in bundles:
        seq_parts.append(b.seq_concat)
        off_parts.append(b.offsets[:-1] + base)
        tgt_parts.append(b.targets)
        base += int(b.seq_concat.shape[0])

    seq_all = np.concatenate(seq_parts, axis=0)
    off_all = np.empty(sum(int(o.shape[0]) for o in off_parts) + 1, dtype=np.int64)
    pos = 0
    for o in off_parts:
        off_all[pos : pos + len(o)] = o
        pos += len(o)
    off_all[pos] = base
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
                shifted_parts.append(b.feat_ids.astype(np.int32) + offset_fid)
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
    off0 = bundle.offsets[idx]
    off1 = bundle.offsets[idx + 1]
    lens = off1 - off0
    new_offsets = np.empty(len(idx) + 1, dtype=np.int64)
    new_offsets[0] = 0
    np.cumsum(lens, out=new_offsets[1:])
    new_seq = np.empty(int(new_offsets[-1]), dtype=np.uint8)
    for j in range(len(idx)):
        ln = int(lens[j])
        if ln > 0:
            new_seq[int(new_offsets[j]) : int(new_offsets[j + 1])] = bundle.seq_concat[
                int(off0[j]) : int(off1[j])
            ]
    return CSRDatasetBundle(
        seq_concat=new_seq,
        offsets=new_offsets,
        targets=bundle.targets[idx].astype(np.float32, copy=True),
        feat_ids=bundle.feat_ids[idx].copy() if bundle.feat_ids is not None else None,
        sense=bundle.sense[idx].copy() if bundle.sense is not None else None,
        feat_type=bundle.feat_type[idx].copy() if bundle.feat_type is not None else None,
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
    ) -> None:
        self.seq_concat = seq_concat
        self.offsets = offsets
        self.targets = targets
        self.batch_size = int(batch_size)
        self.random_pad = bool(random_pad)
        self.seed = int(seed)
        self.seq_len = int(seq_len)
        n = int(targets.shape[0])
        if shuffle:
            rng = np.random.default_rng(self.seed)
            self.order = rng.permutation(n).astype(np.int64)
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
        idx = self.order[st:en]
        bsz = int(idx.shape[0])

        off0 = self.offsets[idx]
        off1 = self.offsets[idx + 1]
        lens = np.minimum(off1 - off0, self.seq_len)

        codes = np.full((bsz, self.seq_len), 4, dtype=np.uint8)
        if self.random_pad:
            rng = np.random.default_rng(self.seed * 1_000_003 + batch_idx)
            max_starts = np.maximum(0, self.seq_len - lens)
            pad_starts = (rng.random(bsz) * (max_starts + 1)).astype(np.int64)
        else:
            pad_starts = (self.seq_len - lens) // 2

        seq_buf = self.seq_concat
        for j in range(bsz):
            ln = int(lens[j])
            if ln > 0:
                ps = int(pad_starts[j])
                s0 = int(off0[j])
                codes[j, ps : ps + ln] = seq_buf[s0 : s0 + ln]

        y = self.targets[idx].astype(np.float32, copy=True)
        return torch.from_numpy(codes), torch.from_numpy(y)


def _pack_encoded_list(encoded: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    n = len(encoded)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    lens = np.array([arr.shape[0] for arr in encoded], dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    seq_concat = np.empty(int(offsets[-1]), dtype=np.uint8)
    for i, arr in enumerate(encoded):
        if arr.shape[0] > 0:
            seq_concat[int(offsets[i]) : int(offsets[i + 1])] = arr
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
    df = pd.read_csv(fpath, sep=delimiter, nrows=max_rows, low_memory=False)

    if seq_col not in df.columns:
        raise KeyError(
            f"Sequence column '{seq_col}' not found in {fpath}. Available: {list(df.columns)}"
        )
    if target_col not in df.columns:
        raise KeyError(
            f"Target column '{target_col}' not found in {fpath}. Available: {list(df.columns)}"
        )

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
    raw_seqs = df[seq_col].fillna("").astype(str).to_numpy()
    non_empty_mask = notna_mask & np.array([bool("".join(s.split())) for s in raw_seqs], dtype=bool)
    n_dropped_empty = int((finite_mask & ~non_empty_mask).sum())
    if n_dropped_empty > 0:
        logger.warning("Dropped %d rows with empty sequences from %s", n_dropped_empty, fpath)

    valid_mask = finite_mask & non_empty_mask
    df_valid = df.loc[valid_mask].reset_index(drop=True)
    targets = raw_targets[valid_mask].astype(np.float32)

    encoded = [
        encode_wrapped_seq_to_uint8(
            s, adaptor_5p=adaptor_5p, adaptor_3p=adaptor_3p, max_len=seq_len
        )
        for s in df_valid[seq_col].astype(str)
    ]
    seq_concat, offsets = _pack_encoded_list(encoded)

    feat_ids: np.ndarray | None = None
    feat_names: list[str] | None = None
    if feat_col is not None and feat_col in df_valid.columns:
        cat = pd.Categorical(df_valid[feat_col].astype(str))
        feat_ids = cat.codes.astype(np.int32)
        feat_names = [str(c) for c in cat.categories]

    sense: np.ndarray | None = None
    if sense_col is not None and sense_col in df_valid.columns:
        col_str = df_valid[sense_col].astype(str).str.strip().str.lower()
        sense = col_str.isin({"1", "true", "+", "sense"}).to_numpy(dtype=np.uint8)

    feat_type: np.ndarray | None = None
    if feat_type_col is not None and feat_type_col in df_valid.columns:
        feat_type = (
            pd.to_numeric(df_valid[feat_type_col], errors="coerce")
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
    fasta_path: Path, keep_chroms: set[str] | None = None
) -> dict[str, np.ndarray]:
    """Load reference FASTA (plain or .gz) chromosomes directly as compact uint8 arrays."""
    opener = gzip.open if fasta_path.suffix.lower() == ".gz" else open
    chrom_arrays: dict[str, np.ndarray] = {}
    cur_name: str | None = None
    chunks: list[bytes] = []

    with opener(fasta_path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if cur_name is not None and (keep_chroms is None or cur_name in keep_chroms):
                    raw = b"".join(chunks)
                    chrom_arrays[cur_name] = BASE_LUT[np.frombuffer(raw, dtype=np.uint8)].copy()
                cur_name = line[1:].strip().split()[0].decode("ascii", errors="replace")
                chunks = []
            elif cur_name is not None and (keep_chroms is None or cur_name in keep_chroms):
                chunks.append(line.rstrip(b"\r\n"))

    if cur_name is not None and (keep_chroms is None or cur_name in keep_chroms):
        raw = b"".join(chunks)
        chrom_arrays[cur_name] = BASE_LUT[np.frombuffer(raw, dtype=np.uint8)].copy()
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
    df = pd.read_csv(bpath, sep="\t", nrows=max_rows, low_memory=False)

    chr_col = "chr" if "chr" in df.columns else ("chrom" if "chrom" in df.columns else None)
    if chr_col is None or "start" not in df.columns or "end" not in df.columns:
        raise KeyError(
            f"BED file {bpath} must contain 'chr'/'chrom', 'start', and 'end'. "
            f"Found: {list(df.columns)}"
        )
    if target_col not in df.columns:
        raise KeyError(
            f"Target column '{target_col}' not found in {bpath}. Found: {list(df.columns)}"
        )

    needed_chroms = set(df[chr_col].astype(str).unique())
    chrom_codes = _load_reference_chrom_codes(fpath, keep_chroms=needed_chroms)
    chrom_lens = {k: int(v.shape[0]) for k, v in chrom_codes.items()}

    raw_targets = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(raw_targets)
    n_dropped_nonfinite = int((~finite_mask).sum())

    chroms_arr = df[chr_col].astype(str).to_numpy()
    starts_arr = pd.to_numeric(df["start"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    ends_arr = pd.to_numeric(df["end"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)

    in_chrom = np.array([c in chrom_lens for c in chroms_arr], dtype=bool)
    c_lens = np.array([chrom_lens.get(c, 0) for c in chroms_arr], dtype=np.int64)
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

    valid = finite_mask & in_chrom & in_bounds
    df_valid = df.loc[valid].reset_index(drop=True)
    targets = raw_targets[valid].astype(np.float32)

    n = len(df_valid)
    v_chroms = df_valid[chr_col].astype(str).to_numpy()
    v_starts = df_valid["start"].to_numpy(dtype=np.int64)
    v_ends = df_valid["end"].to_numpy(dtype=np.int64)
    v_strands = (
        df_valid["strand"].astype(str).to_numpy()
        if "strand" in df_valid.columns
        else np.full(n, "+")
    )

    a5_codes = BASE_LUT[np.frombuffer(adaptor_5p.encode("ascii", errors="replace"), dtype=np.uint8)]
    a3_codes = BASE_LUT[np.frombuffer(adaptor_3p.encode("ascii", errors="replace"), dtype=np.uint8)]
    a5_len = int(a5_codes.shape[0])
    a3_len = int(a3_codes.shape[0])

    frag_lens = np.minimum(v_ends - v_starts, seq_len)
    wrapped_lens = np.minimum(frag_lens + a5_len + a3_len, seq_len)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(wrapped_lens, out=offsets[1:])
    seq_concat = np.full(int(offsets[-1]), 4, dtype=np.uint8)

    for i in range(n):
        ch_arr = chrom_codes[v_chroms[i]]
        frag = ch_arr[int(v_starts[i]) : int(v_ends[i])]
        if v_strands[i] == "-":
            frag = RC_CODE_LUT[frag[::-1]]
        out_st = int(offsets[i])
        out_end = int(offsets[i + 1])
        wlen = out_end - out_st
        pos = out_st
        n_a5 = min(a5_len, wlen)
        if n_a5 > 0:
            seq_concat[pos : pos + n_a5] = a5_codes[:n_a5]
            pos += n_a5
        rem = out_end - pos
        n_frag = min(int(frag.shape[0]), rem)
        if n_frag > 0:
            seq_concat[pos : pos + n_frag] = frag[:n_frag]
            pos += n_frag
        rem = out_end - pos
        if rem > 0:
            seq_concat[pos : pos + rem] = a3_codes[:rem]

    feat_ids: np.ndarray | None = None
    feat_names: list[str] | None = None
    if "FEAT" in df_valid.columns:
        cat = pd.Categorical(df_valid["FEAT"].astype(str))
        feat_ids = cat.codes.astype(np.int32)
        feat_names = [str(c) for c in cat.categories]

    sense: np.ndarray | None = None
    if "FEATsense" in df_valid.columns:
        s_str = df_valid["FEATsense"].astype(str).str.strip().str.lower()
        sense = s_str.isin({"true", "1", "+", "sense"}).to_numpy(dtype=np.uint8)

    feat_type: np.ndarray | None = None
    if "FEATtype" in df_valid.columns:
        feat_type = (
            pd.to_numeric(df_valid["FEATtype"], errors="coerce").fillna(-1).to_numpy(dtype=np.int8)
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
    arr: np.ndarray, valid_indices: np.ndarray, seq_len: int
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

    encoded: list[np.ndarray] = []
    for idx in valid_indices:
        mat = np.asarray(arr[int(idx)], dtype=np.float32)
        if channels_first:
            mat = mat.T  # (L, 4)
        base_max = mat.max(axis=1)
        nonzero = np.flatnonzero(base_max > 0.5)
        if nonzero.size == 0:
            encoded.append(np.empty(0, dtype=np.uint8))
            continue
        s0 = int(nonzero[0])
        s1 = int(nonzero[-1]) + 1
        span = mat[s0:s1]
        codes = np.argmax(span, axis=1).astype(np.uint8)
        codes[span.max(axis=1) <= 0.5] = 4
        if codes.shape[0] > seq_len:
            codes = codes[:seq_len]
        encoded.append(codes)
    return _pack_encoded_list(encoded)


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
                raw_strs = x_ds[:]
                encoded: list[np.ndarray] = []
                for idx in valid_idx:
                    item = raw_strs[int(idx)]
                    text = (
                        item.decode("utf-8") if isinstance(item, (bytes, np.bytes_)) else str(item)
                    )
                    encoded.append(
                        encode_wrapped_seq_to_uint8(
                            text, adaptor_5p=adaptor_5p, adaptor_3p=adaptor_3p, max_len=seq_len
                        )
                    )
                seq_concat, offsets = _pack_encoded_list(encoded)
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
