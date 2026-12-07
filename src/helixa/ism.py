"""Batched single-nucleotide in-silico mutagenesis (ISM) for Helixa."""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from helixa.encoding import (
    _BASE_BYTES_TABLE,
    read_fasta,
    sanitize_header,
    validate_dna_sequence,
)
from helixa.motifs import (
    CompiledMotifSet,
    MotifPWM,
    compile_motifs,
    load_motifs,
    scan_ism_with_motifs,
)

if TYPE_CHECKING:
    from helixa.model import HelixaEnsemble

_BASES = "ACGT"
_EMPTY_HIT_COLUMNS = [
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
_ALT_BASES_U8 = np.arange(4, dtype=np.uint8)[None, :]


@dataclass
class ISMResult:
    """Per-position in-silico mutagenesis deltas, nucleotide importance, and motif hits."""

    header: str
    safe_id: str
    sequence: str
    ref_activity: float
    delta_matrix: np.ndarray  # shape (L, 4): pred(mut_i->b) - ref_activity
    importance: np.ndarray  # shape (L,): -mean(non-ref deltas)
    motif_hits: pd.DataFrame


def _encode_adaptor(adaptor: str) -> np.ndarray:
    return np.frombuffer(
        adaptor.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE),
        dtype=np.uint8,
    )


def _prepare_ism_batch(
    sequence: str,
    model_seq_len: int,
    a5_codes: np.ndarray,
    a3_codes: np.ndarray,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized mutant batch builder returning (seq, seq_codes, mut_pos, mut_alt, batch_codes)."""
    seq = validate_dna_sequence(sequence).upper()
    seq_len = len(seq)
    seq_codes = np.frombuffer(
        seq.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE),
        dtype=np.uint8,
    )
    a5_len = int(a5_codes.shape[0])
    a3_len = int(a3_codes.shape[0])
    wrapped_len = min(a5_len + seq_len + a3_len, model_seq_len)
    pad_start = (model_seq_len - wrapped_len) // 2

    base_codes = np.full(model_seq_len, 4, dtype=np.uint8)
    pos = pad_start
    n_a5 = min(a5_len, wrapped_len)
    if n_a5 > 0:
        base_codes[pos : pos + n_a5] = a5_codes[:n_a5]
        pos += n_a5
    n_seq = min(seq_len, wrapped_len - n_a5)
    if n_seq > 0:
        base_codes[pos : pos + n_seq] = seq_codes[:n_seq]
        pos += n_seq
    n_a3 = min(a3_len, wrapped_len - n_a5 - n_seq)
    if n_a3 > 0:
        base_codes[pos : pos + n_a3] = a3_codes[:n_a3]

    active_len = min(seq_len, max(0, model_seq_len - a5_len))
    if active_len > 0:
        mut_pos, mut_alt = np.nonzero(_ALT_BASES_U8 != seq_codes[:active_len, None])
    else:
        mut_pos = np.empty(0, dtype=np.int64)
        mut_alt = np.empty(0, dtype=np.int64)

    n_muts = int(mut_pos.shape[0])
    batch_codes = np.empty((1 + n_muts, model_seq_len), dtype=np.uint8)
    batch_codes[:] = base_codes
    if n_muts > 0:
        row_idx = np.arange(1, 1 + n_muts, dtype=np.int64)
        cols = pad_start + a5_len + mut_pos
        batch_codes[row_idx, cols] = mut_alt.astype(np.uint8, copy=False)

    return seq, seq_codes, mut_pos, mut_alt, batch_codes


def _finalize_ism_result(
    header: str,
    safe_id: str,
    seq: str,
    seq_codes: np.ndarray,
    mut_pos: np.ndarray,
    mut_alt: np.ndarray,
    preds: np.ndarray,
    motifs: Sequence[MotifPWM] | CompiledMotifSet | None,
    scan_motifs: bool,
    pwm_rel_threshold: float,
    min_abs_effect: float,
) -> ISMResult:
    seq_len = len(seq)
    ref_activity = float(preds[0])
    delta_matrix = np.zeros((seq_len, 4), dtype=np.float64)
    if mut_pos.size > 0:
        delta_matrix[mut_pos, mut_alt] = preds[1:] - ref_activity

    # delta_matrix[pos, ref_c] == +0.0 for all ref_c < 4, so sum / denom is bit-exact
    denom = np.where(seq_codes < 4, 3.0, 4.0)
    importance = -delta_matrix.sum(axis=1) / denom

    if scan_motifs:
        eff_motifs: Sequence[MotifPWM] | CompiledMotifSet = (
            motifs if motifs is not None else load_motifs(None)
        )
        motif_hits = scan_ism_with_motifs(
            sequence=seq,
            ism_deltas=importance,
            motifs=eff_motifs,
            pwm_rel_threshold=pwm_rel_threshold,
            min_abs_effect=min_abs_effect,
        )
    else:
        motif_hits = pd.DataFrame(columns=_EMPTY_HIT_COLUMNS)

    return ISMResult(
        header=header,
        safe_id=safe_id,
        sequence=seq,
        ref_activity=ref_activity,
        delta_matrix=delta_matrix,
        importance=importance,
        motif_hits=motif_hits,
    )


def compute_ism(
    ensemble: HelixaEnsemble,
    sequence: str,
    header: str = "seq0",
    safe_id: str | None = None,
    batch_size: int = 512,
    motifs: Sequence[MotifPWM] | CompiledMotifSet | None = None,
    scan_motifs: bool = True,
    pwm_rel_threshold: float = 0.75,
    min_abs_effect: float = 0.05,
) -> ISMResult:
    """Compute exhaustive single-nucleotide mutagenesis in a single batched pass."""
    eff_safe_id = safe_id if safe_id is not None else sanitize_header(header)
    a5_codes = _encode_adaptor(ensemble.config.adaptor_5p)
    a3_codes = _encode_adaptor(ensemble.config.adaptor_3p)
    seq, seq_codes, mut_pos, mut_alt, batch_codes = _prepare_ism_batch(
        sequence, ensemble.seq_len, a5_codes, a3_codes
    )
    preds = ensemble.predict_codes(batch_codes, batch_size=batch_size, return_fold_preds=False)
    return _finalize_ism_result(
        header=header,
        safe_id=eff_safe_id,
        seq=seq,
        seq_codes=seq_codes,
        mut_pos=mut_pos,
        mut_alt=mut_alt,
        preds=preds,
        motifs=motifs,
        scan_motifs=scan_motifs,
        pwm_rel_threshold=pwm_rel_threshold,
        min_abs_effect=min_abs_effect,
    )


def save_ism_result(result: ISMResult, seq_dir: Path | str) -> Path:
    """Persist an ``ISMResult`` to disk matching PARM-style per-sequence output layout."""
    out_dir = Path(seq_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mut_path = out_dir / f"mutagenesis_{result.safe_id}.tsv.gz"
    dm = result.delta_matrix
    lines: list[str] = ["pos\tref\tA\tC\tG\tT\timportance\n"]
    lines.extend(
        f"{pos}\t{base}\t{a!r}\t{c!r}\t{g!r}\t{t!r}\t{imp!r}\n"
        for pos, (base, a, c, g, t, imp) in enumerate(
            zip(
                result.sequence,
                dm[:, 0].tolist(),
                dm[:, 1].tolist(),
                dm[:, 2].tolist(),
                dm[:, 3].tolist(),
                result.importance.tolist(),
                strict=True,
            )
        )
    )
    with gzip.open(mut_path, "wt", encoding="utf-8", compresslevel=1) as fh:
        fh.write("".join(lines))

    result.motif_hits.to_csv(
        out_dir / f"hits_{result.safe_id}.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    meta = {
        "header": result.header,
        "safe_id": result.safe_id,
        "seq_len": len(result.sequence),
        "ref_activity": result.ref_activity,
        "n_motif_hits": int(len(result.motif_hits)),
        "mutagenesis_file": f"mutagenesis_{result.safe_id}.tsv.gz",
        "hits_file": f"hits_{result.safe_id}.tsv.gz",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def load_ism_dir(ism_dir: Path | str) -> ISMResult:
    """Reload a persisted ``ISMResult`` from a directory written by ``save_ism_result``."""
    sdir = Path(ism_dir)
    meta_path = sdir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata.json in ISM directory: {sdir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    safe_id = str(meta["safe_id"])
    mut_path = sdir / str(meta.get("mutagenesis_file", f"mutagenesis_{safe_id}.tsv.gz"))
    hits_path = sdir / str(meta.get("hits_file", f"hits_{safe_id}.tsv.gz"))

    mut_df = pd.read_csv(
        mut_path,
        sep="\t",
        dtype={
            "pos": np.int64,
            "ref": str,
            "A": np.float64,
            "C": np.float64,
            "G": np.float64,
            "T": np.float64,
            "importance": np.float64,
        },
    )
    sequence = "".join(mut_df["ref"].astype(str).tolist())
    delta_matrix = mut_df[["A", "C", "G", "T"]].to_numpy(dtype=np.float64)
    importance = mut_df["importance"].to_numpy(dtype=np.float64)
    motif_hits = pd.read_csv(hits_path, sep="\t") if hits_path.exists() else pd.DataFrame()

    return ISMResult(
        header=str(meta["header"]),
        safe_id=safe_id,
        sequence=sequence,
        ref_activity=float(meta["ref_activity"]),
        delta_matrix=delta_matrix,
        importance=importance,
        motif_hits=motif_hits,
    )


def run_mutagenesis_fasta(
    ensemble: HelixaEnsemble,
    fasta_path: Path | str,
    output_dir: Path | str,
    batch_size: int = 512,
    motifs: Sequence[MotifPWM] | CompiledMotifSet | None = None,
    scan_motifs: bool = True,
    pwm_rel_threshold: float = 0.75,
    min_abs_effect: float = 0.05,
) -> list[ISMResult]:
    """Run ISM (+ optional PWM motif scanning) on every sequence in a FASTA file."""
    records = read_fasta(fasta_path)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if not records:
        return []

    compiled_motifs: CompiledMotifSet | None = None
    if scan_motifs:
        if isinstance(motifs, CompiledMotifSet):
            compiled_motifs = motifs
        else:
            raw_motifs = list(motifs) if motifs is not None else load_motifs(None)
            compiled_motifs = compile_motifs(raw_motifs)

    a5_codes = _encode_adaptor(ensemble.config.adaptor_5p)
    a3_codes = _encode_adaptor(ensemble.config.adaptor_3p)
    model_seq_len = ensemble.seq_len
    target_rows = max(8192, batch_size * 16)

    used_ids: set[str] = set()
    results: list[ISMResult] = []
    pending_meta: list[tuple[str, str, str, np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    pending_batches: list[np.ndarray] = []
    pending_rows = 0

    def _flush_super_batch() -> None:
        nonlocal pending_rows
        if not pending_batches:
            return
        super_codes = (
            pending_batches[0]
            if len(pending_batches) == 1
            else np.concatenate(pending_batches, axis=0)
        )
        super_preds = ensemble.predict_codes(
            super_codes, batch_size=batch_size, return_fold_preds=False
        )
        for header, unique_id, seq, seq_codes, mut_pos, mut_alt, row_st, row_en in pending_meta:
            res = _finalize_ism_result(
                header=header,
                safe_id=unique_id,
                seq=seq,
                seq_codes=seq_codes,
                mut_pos=mut_pos,
                mut_alt=mut_alt,
                preds=super_preds[row_st:row_en],
                motifs=compiled_motifs,
                scan_motifs=scan_motifs,
                pwm_rel_threshold=pwm_rel_threshold,
                min_abs_effect=min_abs_effect,
            )
            save_ism_result(res, out_root / unique_id)
            results.append(res)
        pending_meta.clear()
        pending_batches.clear()
        pending_rows = 0

    for header, raw_seq in records:
        base_id = sanitize_header(header)
        unique_id = base_id
        suffix = 2
        while unique_id in used_ids:
            unique_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(unique_id)

        seq, seq_codes, mut_pos, mut_alt, batch_codes = _prepare_ism_batch(
            raw_seq, model_seq_len, a5_codes, a3_codes
        )
        n_rows = int(batch_codes.shape[0])
        if pending_rows > 0 and pending_rows + n_rows > target_rows:
            _flush_super_batch()

        row_st = pending_rows
        row_en = row_st + n_rows
        pending_meta.append(
            (header, unique_id, seq, seq_codes, mut_pos, mut_alt, row_st, row_en)
        )
        pending_batches.append(batch_codes)
        pending_rows = row_en

    _flush_super_batch()
    return results
