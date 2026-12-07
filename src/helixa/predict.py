"""Zero-shot promoter activity prediction and variant effect scoring for Helixa."""

from __future__ import annotations

import gzip
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np
import pandas as pd

from helixa.encoding import encode_validated_seqs_centered, read_fasta, validate_dna_sequence

if TYPE_CHECKING:
    from helixa.model import HelixaEnsemble

logger = logging.getLogger(__name__)


def predict_sequences(
    ensemble: HelixaEnsemble,
    seqs: Sequence[str],
    headers: Sequence[str] | None = None,
    batch_size: int = 512,
    include_fold_std: bool = False,
) -> pd.DataFrame:
    """Predict promoter activity for DNA sequences and return a PARM-compatible DataFrame."""
    if headers is not None and len(headers) != len(seqs):
        raise ValueError(f"Length mismatch: got {len(seqs)} sequences and {len(headers)} headers.")
    seq_list = [validate_dna_sequence(s) for s in seqs]
    hdr_list = list(headers) if headers is not None else [f"seq_{i}" for i in range(len(seq_list))]
    pred_col = f"prediction_{ensemble.cell_type}"

    if not seq_list:
        cols = ["sequence", "header", pred_col]
        if include_fold_std:
            cols.append("prediction_std")
            cols.extend(f"fold_{fid}" for fid in ensemble.fold_ids)
        return pd.DataFrame(columns=cols)

    codes = encode_validated_seqs_centered(
        seq_list,
        seq_len=ensemble.seq_len,
        adaptor_5p=ensemble.config.adaptor_5p,
        adaptor_3p=ensemble.config.adaptor_3p,
    )
    if include_fold_std:
        mean_preds, fold_preds = ensemble.predict_codes(
            codes, batch_size=batch_size, return_fold_preds=True
        )
        data: dict[str, Any] = {
            "sequence": seq_list,
            "header": hdr_list,
            pred_col: mean_preds.astype(np.float64),
            "prediction_std": (
                fold_preds.std(axis=0, ddof=0)
                if fold_preds.shape[0] > 1
                else np.zeros_like(mean_preds)
            ),
        }
        for idx, fid in enumerate(ensemble.fold_ids):
            data[f"fold_{fid}"] = fold_preds[idx]
    else:
        mean_preds = ensemble.predict_codes(
            codes, batch_size=batch_size, return_fold_preds=False
        )
        data = {
            "sequence": seq_list,
            "header": hdr_list,
            pred_col: mean_preds.astype(np.float64),
        }
    return pd.DataFrame(data)


def predict_fasta(
    ensemble: HelixaEnsemble,
    fasta_path: Path | str,
    output_path: Path | str | None = None,
    batch_size: int = 512,
    include_fold_std: bool = False,
) -> pd.DataFrame:
    """Predict promoter activity for every record in a FASTA (plain or ``.gz``) file."""
    records = read_fasta(fasta_path)
    headers = [r[0] for r in records]
    seqs = [r[1] for r in records]
    df = predict_sequences(
        ensemble=ensemble,
        seqs=seqs,
        headers=headers,
        batch_size=batch_size,
        include_fold_std=include_fold_std,
    )
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, sep="\t", index=False)
    return df


def _is_vcf_path(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return name.endswith(".vcf")


def _parse_fai(fai_path: Path) -> dict[str, tuple[int, int, int, int]]:
    """Parse a samtools ``.fai`` index into ``{name: (len, offset, linebases, linewidth)}``."""
    index: dict[str, tuple[int, int, int, int]] = {}
    with open(fai_path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            name = parts[0].split()[0]
            index[name] = (int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
    return index


def _fetch_fai_window(
    fh: BinaryIO, entry: tuple[int, int, int, int], start: int, end: int
) -> str:
    """Seek and read uppercase ASCII sequence for 0-based ``[start, end)`` via a ``.fai`` entry."""
    if end <= start:
        return ""
    _, offset, linebases, linewidth = entry
    byte_start = offset + (start // linebases) * linewidth + (start % linebases)
    last = end - 1
    byte_end = offset + (last // linebases) * linewidth + (last % linebases) + 1
    fh.seek(byte_start)
    raw = fh.read(byte_end - byte_start)
    return raw.translate(None, delete=b"\r\n").upper().decode("ascii", errors="replace")


def _scan_vcf_chroms(vcf_path: Path) -> set[str]:
    """Pre-scan a VCF/VCF.gz file to collect unique referenced chromosome names."""
    opener = gzip.open if vcf_path.suffix.lower() == ".gz" else open
    needed: set[str] = set()
    with opener(vcf_path, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            tab_idx = line.find("\t")
            if tab_idx > 0:
                needed.add(line[:tab_idx])
    return needed


def _load_vcf_ref_contigs(
    fasta_path: Path,
    keep_chroms: set[str],
    *,
    _chunk_size: int = 16 << 20,
) -> dict[str, bytes]:
    """Stream FASTA/FASTA.gz binary chunks and retain only needed uppercase contigs as ``bytes``."""
    if not keep_chroms:
        return {}
    opener = gzip.open if fasta_path.suffix.lower() == ".gz" else open
    contigs: dict[str, bytes] = {}
    cur_name: str | None = None
    cur_keep = False
    cur_buf = bytearray()
    header_buf = bytearray()
    in_header = False
    at_line_start = True

    def _flush() -> None:
        nonlocal cur_buf
        if cur_name is not None and cur_keep:
            contigs[cur_name] = bytes(cur_buf)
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
                    cur_keep = cur_name in keep_chroms
                    header_buf.clear()
                    in_header = False
                    at_line_start = True
                    pos = nl + 1
                else:
                    if at_line_start and chunk[pos] == 62:  # '>'
                        _flush()
                        in_header = True
                        at_line_start = False
                        pos += 1
                        continue
                    nxt = chunk.find(b"\n>", pos)
                    if nxt == -1:
                        if cur_name is not None and cur_keep:
                            cur_buf.extend(chunk[pos:].translate(None, delete=b"\r\n").upper())
                        at_line_start = chunk[n - 1] == 10  # '\n'
                        break
                    if cur_name is not None and cur_keep:
                        cur_buf.extend(chunk[pos:nxt].translate(None, delete=b"\r\n").upper())
                    _flush()
                    in_header = True
                    at_line_start = False
                    pos = nxt + 2

    if in_header:
        parts = bytes(header_buf).strip().split()
        cur_name = parts[0].decode("ascii", errors="replace") if parts else ""
        cur_keep = cur_name in keep_chroms
    _flush()
    return contigs


def _load_vcf_variants(
    vcf_path: Path,
    reference_fasta: Path,
    window_size: int = 232,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Parse VCF/VCF.gz records and extract centered ref/alt sequence pairs from a FASTA."""
    fai_path = Path(f"{reference_fasta}.fai")
    use_fai = reference_fasta.suffix.lower() != ".gz" and fai_path.is_file()
    fai_index = _parse_fai(fai_path) if use_fai else None
    ref_map: dict[str, bytes] | None = None
    if fai_index is None:
        needed_chroms = _scan_vcf_chroms(vcf_path)
        ref_map = _load_vcf_ref_contigs(reference_fasta, needed_chroms)

    opener = gzip.open if vcf_path.suffix.lower() == ".gz" else open
    meta_rows: list[dict[str, Any]] = []
    ref_seqs: list[str] = []
    alt_seqs: list[str] = []

    half = window_size // 2
    fa_fh: BinaryIO | None = open(reference_fasta, "rb") if fai_index is not None else None
    try:
        with opener(vcf_path, "rt", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 5:
                    raise ValueError(f"Malformed VCF line {line_no} in {vcf_path}: {line!r}")
                chrom, pos_s, vid, ref_allele, alt_field = parts[:5]
                pos_1based = int(pos_s)
                pos0 = pos_1based - 1
                ref_u = ref_allele.strip().upper()

                if fai_index is not None:
                    entry = fai_index.get(chrom)
                    if entry is None:
                        logger.warning(
                            "Skipping VCF variant %s on missing chrom '%s'", vid, chrom
                        )
                        continue
                    chrom_len = entry[0]
                    if pos0 < 0 or pos0 + len(ref_u) > chrom_len:
                        logger.warning(
                            "Skipping out-of-bounds VCF variant %s:%d", chrom, pos_1based
                        )
                        continue
                    win_start = max(0, pos0 - half)
                    min_end = pos0 + len(ref_u)
                    win_end = min(chrom_len, max(win_start + window_size, min_end))
                    if win_end - win_start < window_size:
                        win_start = max(0, win_end - window_size)
                    rel_pos = pos0 - win_start
                    assert fa_fh is not None
                    ref_win = _fetch_fai_window(fa_fh, entry, win_start, win_end)
                    obs_ref = ref_win[rel_pos : rel_pos + len(ref_u)]
                else:
                    assert ref_map is not None
                    chrom_bytes = ref_map.get(chrom)
                    if chrom_bytes is None:
                        logger.warning(
                            "Skipping VCF variant %s on missing chrom '%s'", vid, chrom
                        )
                        continue
                    chrom_len = len(chrom_bytes)
                    if pos0 < 0 or pos0 + len(ref_u) > chrom_len:
                        logger.warning(
                            "Skipping out-of-bounds VCF variant %s:%d", chrom, pos_1based
                        )
                        continue
                    win_start = max(0, pos0 - half)
                    min_end = pos0 + len(ref_u)
                    win_end = min(chrom_len, max(win_start + window_size, min_end))
                    if win_end - win_start < window_size:
                        win_start = max(0, win_end - window_size)
                    rel_pos = pos0 - win_start
                    ref_win = chrom_bytes[win_start:win_end].decode("ascii", errors="replace")
                    obs_ref = ref_win[rel_pos : rel_pos + len(ref_u)]

                if obs_ref != ref_u:
                    raise ValueError(
                        f"REF mismatch at {chrom}:{pos_1based} ({vid}): "
                        f"VCF has '{ref_u}', reference FASTA has '{obs_ref}'"
                    )

                for alt_raw in alt_field.split(","):
                    alt_u = alt_raw.strip().upper()
                    if (
                        not alt_u
                        or alt_u in {".", "*"}
                        or alt_u.startswith("<")
                        or "[" in alt_u
                        or "]" in alt_u
                    ):
                        logger.warning(
                            "Skipping symbolic/missing VCF ALT allele '%s' (%s)", alt_u, vid
                        )
                        continue
                    alt_win = ref_win[:rel_pos] + alt_u + ref_win[rel_pos + len(ref_u) :]
                    meta_rows.append(
                        {
                            "id": vid if vid != "." else f"{chrom}:{pos_1based}:{ref_u}>{alt_u}",
                            "chrom": chrom,
                            "pos": pos_1based,
                            "ref": ref_u,
                            "alt": alt_u,
                        }
                    )
                    ref_seqs.append(ref_win)
                    alt_seqs.append(alt_win)
    finally:
        if fa_fh is not None:
            fa_fh.close()

    return meta_rows, ref_seqs, alt_seqs


def _load_tabular_variants(
    table_path: Path,
    one_based: bool = False,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    name = table_path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    sep = "," if name.endswith(".csv") else "\t"
    headers = list(pd.read_csv(table_path, sep=sep, nrows=0).columns)
    header_set = set(headers)

    meta_rows: list[dict[str, Any]] = []
    ref_seqs: list[str] = []
    alt_seqs: list[str] = []

    if {"ref_seq", "alt_seq"}.issubset(header_set):
        has_id = "id" in header_set
        usecols = ["id", "ref_seq", "alt_seq"] if has_id else ["ref_seq", "alt_seq"]
        df = pd.read_csv(table_path, sep=sep, usecols=usecols, low_memory=False)
        ids = (
            [str(v) for v in df["id"].tolist()]
            if has_id
            else [f"var_{idx}" for idx in range(len(df))]
        )
        for vid, raw_r, raw_a in zip(
            ids, df["ref_seq"].astype(str).tolist(), df["alt_seq"].astype(str).tolist(), strict=True
        ):
            r_seq = validate_dna_sequence(raw_r)
            a_seq = validate_dna_sequence(raw_a)
            meta_rows.append({"id": vid})
            ref_seqs.append(r_seq)
            alt_seqs.append(a_seq)
        return meta_rows, ref_seqs, alt_seqs

    if {"sequence", "pos", "ref", "alt"}.issubset(header_set):
        has_id = "id" in header_set
        usecols = (
            ["id", "sequence", "pos", "ref", "alt"]
            if has_id
            else ["sequence", "pos", "ref", "alt"]
        )
        df = pd.read_csv(table_path, sep=sep, usecols=usecols, low_memory=False)
        ids = (
            [str(v) for v in df["id"].tolist()]
            if has_id
            else [f"var_{idx}" for idx in range(len(df))]
        )
        for vid, raw_seq, raw_pos, raw_ref, raw_alt in zip(
            ids,
            df["sequence"].astype(str).tolist(),
            df["pos"].tolist(),
            df["ref"].astype(str).tolist(),
            df["alt"].astype(str).tolist(),
            strict=True,
        ):
            seq = validate_dna_sequence(raw_seq).upper()
            pos_val = int(raw_pos)
            pos0 = pos_val - 1 if one_based else pos_val
            ref_u = raw_ref.strip().upper()
            alt_u = raw_alt.strip().upper()
            if pos0 < 0 or pos0 + len(ref_u) > len(seq):
                raise ValueError(
                    f"Variant '{vid}' pos={pos_val} (ref len {len(ref_u)}) out of bounds "
                    f"for sequence length {len(seq)}"
                )
            obs = seq[pos0 : pos0 + len(ref_u)]
            if obs != ref_u:
                raise ValueError(
                    f"REF mismatch for variant '{vid}' at pos={pos_val}: "
                    f"expected '{ref_u}', found '{obs}'"
                )
            alt_seq = seq[:pos0] + alt_u + seq[pos0 + len(ref_u) :]
            meta_rows.append({"id": vid, "pos": pos_val, "ref": ref_u, "alt": alt_u})
            ref_seqs.append(seq)
            alt_seqs.append(alt_seq)
        return meta_rows, ref_seqs, alt_seqs

    raise ValueError(
        f"Variant table {table_path} must contain either ('ref_seq', 'alt_seq') or "
        f"('sequence', 'pos', 'ref', 'alt'). Found: {headers}"
    )


def score_variants(
    ensemble: HelixaEnsemble,
    variants_path: Path | str,
    output_path: Path | str | None = None,
    reference_fasta: Path | str | None = None,
    window_size: int = 232,
    one_based: bool = False,
    batch_size: int = 512,
) -> pd.DataFrame:
    """Score zero-shot promoter activity changes (``alt - ref``) for SNVs and indels.

    Accepts TSV/CSV (``ref_seq``/``alt_seq`` or ``sequence``/``pos``/``ref``/``alt``) or
    VCF/VCF.gz paired with ``reference_fasta``.
    """
    vpath = Path(variants_path)
    if _is_vcf_path(vpath):
        if reference_fasta is None:
            raise ValueError("VCF variant scoring requires reference_fasta.")
        meta_rows, ref_seqs, alt_seqs = _load_vcf_variants(
            vpath, Path(reference_fasta), window_size=window_size
        )
    else:
        meta_rows, ref_seqs, alt_seqs = _load_tabular_variants(vpath, one_based=one_based)

    if not meta_rows:
        out_df = pd.DataFrame(
            columns=["id", "ref_activity", "alt_activity", "delta_activity", "delta_std"]
        )
    else:
        n = len(ref_seqs)
        # Deduplicate ref & alt sequences while preserving first-seen order
        uniq_map: dict[str, int] = {}
        unique_seqs: list[str] = []
        ref_idx = np.empty(n, dtype=np.int64)
        alt_idx = np.empty(n, dtype=np.int64)
        for i, seq in enumerate(ref_seqs):
            u_id = uniq_map.get(seq)
            if u_id is None:
                u_id = len(unique_seqs)
                uniq_map[seq] = u_id
                unique_seqs.append(validate_dna_sequence(seq))
            ref_idx[i] = u_id
        for i, seq in enumerate(alt_seqs):
            u_id = uniq_map.get(seq)
            if u_id is None:
                u_id = len(unique_seqs)
                uniq_map[seq] = u_id
                unique_seqs.append(validate_dna_sequence(seq))
            alt_idx[i] = u_id

        codes = encode_validated_seqs_centered(
            unique_seqs,
            seq_len=ensemble.seq_len,
            adaptor_5p=ensemble.config.adaptor_5p,
            adaptor_3p=ensemble.config.adaptor_3p,
        )
        uniq_mean, uniq_folds = ensemble.predict_codes(
            codes, batch_size=batch_size, return_fold_preds=True
        )
        ref_mean = uniq_mean[ref_idx]
        alt_mean = uniq_mean[alt_idx]
        fold_deltas = uniq_folds[:, alt_idx] - uniq_folds[:, ref_idx]
        delta_mean = alt_mean - ref_mean
        delta_std = (
            fold_deltas.std(axis=0, ddof=0)
            if fold_deltas.shape[0] > 1
            else np.zeros_like(delta_mean)
        )

        out_df = pd.DataFrame(meta_rows)
        out_df["ref_activity"] = ref_mean.astype(np.float64)
        out_df["alt_activity"] = alt_mean.astype(np.float64)
        out_df["delta_activity"] = delta_mean.astype(np.float64)
        out_df["delta_std"] = delta_std.astype(np.float64)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_name = out_p.name.lower()
        if out_name.endswith(".gz"):
            out_name = out_name[:-3]
        sep = "," if out_name.endswith(".csv") else "\t"
        out_df.to_csv(out_p, sep=sep, index=False)
    return out_df
