"""Zero-shot promoter activity prediction and variant effect scoring for Helixa."""

from __future__ import annotations

import gzip
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from helixa.encoding import read_fasta, validate_dna_sequence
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

    mean_preds, fold_preds = ensemble.predict(
        seq_list, batch_size=batch_size, return_fold_preds=True
    )
    data: dict[str, Any] = {
        "sequence": seq_list,
        "header": hdr_list,
        pred_col: mean_preds.astype(np.float64),
    }
    if include_fold_std:
        data["prediction_std"] = (
            fold_preds.std(axis=0, ddof=0) if fold_preds.shape[0] > 1 else np.zeros_like(mean_preds)
        )
        for idx, fid in enumerate(ensemble.fold_ids):
            data[f"fold_{fid}"] = fold_preds[idx]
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


def _load_vcf_variants(
    vcf_path: Path,
    reference_fasta: Path,
    window_size: int = 232,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Parse VCF/VCF.gz records and extract centered ref/alt sequence pairs from a FASTA."""
    ref_records = read_fasta(reference_fasta)
    ref_map = {hdr.split()[0]: seq.upper() for hdr, seq in ref_records}

    opener = gzip.open if vcf_path.suffix.lower() == ".gz" else open
    meta_rows: list[dict[str, Any]] = []
    ref_seqs: list[str] = []
    alt_seqs: list[str] = []

    half = window_size // 2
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
            if chrom not in ref_map:
                logger.warning("Skipping VCF variant %s on missing chrom '%s'", vid, chrom)
                continue
            chrom_seq = ref_map[chrom]
            if pos0 < 0 or pos0 + len(ref_u) > len(chrom_seq):
                logger.warning("Skipping out-of-bounds VCF variant %s:%d", chrom, pos_1based)
                continue
            obs_ref = chrom_seq[pos0 : pos0 + len(ref_u)]
            if obs_ref != ref_u:
                raise ValueError(
                    f"REF mismatch at {chrom}:{pos_1based} ({vid}): "
                    f"VCF has '{ref_u}', reference FASTA has '{obs_ref}'"
                )

            win_start = max(0, pos0 - half)
            min_end = pos0 + len(ref_u)
            win_end = min(len(chrom_seq), max(win_start + window_size, min_end))
            if win_end - win_start < window_size:
                win_start = max(0, win_end - window_size)
            rel_pos = pos0 - win_start
            ref_win = chrom_seq[win_start:win_end]

            for alt_raw in alt_field.split(","):
                alt_u = alt_raw.strip().upper()
                if (
                    not alt_u
                    or alt_u in {".", "*"}
                    or alt_u.startswith("<")
                    or "[" in alt_u
                    or "]" in alt_u
                ):
                    logger.warning("Skipping symbolic/missing VCF ALT allele '%s' (%s)", alt_u, vid)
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

    return meta_rows, ref_seqs, alt_seqs


def _load_tabular_variants(
    table_path: Path,
    one_based: bool = False,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    name = table_path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    sep = "," if name.endswith(".csv") else "\t"
    df = pd.read_csv(table_path, sep=sep, low_memory=False)

    meta_rows: list[dict[str, Any]] = []
    ref_seqs: list[str] = []
    alt_seqs: list[str] = []

    if {"ref_seq", "alt_seq"}.issubset(df.columns):
        for idx, row in df.iterrows():
            vid = str(row["id"]) if "id" in df.columns else f"var_{idx}"
            r_seq = validate_dna_sequence(str(row["ref_seq"]))
            a_seq = validate_dna_sequence(str(row["alt_seq"]))
            meta_rows.append({"id": vid})
            ref_seqs.append(r_seq)
            alt_seqs.append(a_seq)
        return meta_rows, ref_seqs, alt_seqs

    if {"sequence", "pos", "ref", "alt"}.issubset(df.columns):
        for idx, row in df.iterrows():
            vid = str(row["id"]) if "id" in df.columns else f"var_{idx}"
            seq = validate_dna_sequence(str(row["sequence"])).upper()
            pos_val = int(row["pos"])
            pos0 = pos_val - 1 if one_based else pos_val
            ref_u = str(row["ref"]).strip().upper()
            alt_u = str(row["alt"]).strip().upper()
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
        f"('sequence', 'pos', 'ref', 'alt'). Found: {list(df.columns)}"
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
        # Single batched forward pass over all ref + alt sequences
        all_mean, all_folds = ensemble.predict(
            ref_seqs + alt_seqs, batch_size=batch_size, return_fold_preds=True
        )
        ref_mean = all_mean[:n]
        alt_mean = all_mean[n:]
        fold_deltas = all_folds[:, n:] - all_folds[:, :n]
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
