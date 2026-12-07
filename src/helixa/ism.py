"""Batched single-nucleotide in-silico mutagenesis (ISM) for Helixa."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from helixa.encoding import (
    BASE_LUT,
    pad_codes_centered,
    read_fasta,
    sanitize_header,
    validate_dna_sequence,
)
from helixa.model import HelixaEnsemble
from helixa.motifs import MotifPWM, load_motifs, scan_ism_with_motifs

_BASES = "ACGT"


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


def compute_ism(
    ensemble: HelixaEnsemble,
    sequence: str,
    header: str = "seq0",
    safe_id: str | None = None,
    batch_size: int = 512,
    motifs: Sequence[MotifPWM] | None = None,
    scan_motifs: bool = True,
    pwm_rel_threshold: float = 0.75,
    min_abs_effect: float = 0.05,
) -> ISMResult:
    """Compute exhaustive single-nucleotide mutagenesis in a single batched pass."""
    seq = validate_dna_sequence(sequence).upper()
    seq_len = len(seq)
    eff_safe_id = safe_id if safe_id is not None else sanitize_header(header)

    model_seq_len = ensemble.seq_len
    a5_len = len(ensemble.config.adaptor_5p)
    a3_len = len(ensemble.config.adaptor_3p)

    # Encode reference sequence once; mutate uint8 columns directly for exact & fast parity
    base_codes = pad_codes_centered(
        [seq],
        seq_len=model_seq_len,
        adaptor_5p=ensemble.config.adaptor_5p,
        adaptor_3p=ensemble.config.adaptor_3p,
    )[0]
    wrapped_len = min(a5_len + seq_len + a3_len, model_seq_len)
    pad_start = (model_seq_len - wrapped_len) // 2

    seq_codes = BASE_LUT[np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)]

    # Build list of (seq_pos, alt_base_code, padded_col) for active positions within model_seq_len
    mut_specs: list[tuple[int, int, int]] = []
    for pos in range(seq_len):
        if a5_len + pos >= model_seq_len:
            break
        col = pad_start + a5_len + pos
        ref_code = int(seq_codes[pos])
        for alt_code in range(4):
            if alt_code == ref_code:
                continue
            mut_specs.append((pos, alt_code, col))

    total_rows = 1 + len(mut_specs)
    batch_codes = np.repeat(base_codes[None, :], total_rows, axis=0)
    for row_idx, (_, alt_code, col) in enumerate(mut_specs, start=1):
        batch_codes[row_idx, col] = alt_code

    preds = ensemble.predict_codes(batch_codes, batch_size=batch_size, return_fold_preds=False)
    ref_activity = float(preds[0])

    delta_matrix = np.zeros((seq_len, 4), dtype=np.float64)
    for row_idx, (pos, alt_code, _) in enumerate(mut_specs, start=1):
        delta_matrix[pos, alt_code] = float(preds[row_idx]) - ref_activity

    importance = np.zeros(seq_len, dtype=np.float64)
    for pos in range(seq_len):
        ref_c = int(seq_codes[pos])
        if ref_c < 4:
            importance[pos] = -float(np.delete(delta_matrix[pos], ref_c).mean())
        else:
            importance[pos] = -float(delta_matrix[pos].mean())

    if scan_motifs:
        eff_motifs = list(motifs) if motifs is not None else load_motifs(None)
        motif_hits = scan_ism_with_motifs(
            sequence=seq,
            ism_deltas=delta_matrix,
            motifs=eff_motifs,
            pwm_rel_threshold=pwm_rel_threshold,
            min_abs_effect=min_abs_effect,
        )
    else:
        motif_hits = pd.DataFrame(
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

    return ISMResult(
        header=header,
        safe_id=eff_safe_id,
        sequence=seq,
        ref_activity=ref_activity,
        delta_matrix=delta_matrix,
        importance=importance,
        motif_hits=motif_hits,
    )


def save_ism_result(result: ISMResult, seq_dir: Path | str) -> Path:
    """Persist an ``ISMResult`` to disk matching PARM-style per-sequence output layout."""
    out_dir = Path(seq_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mut_df = pd.DataFrame(
        {
            "pos": np.arange(len(result.sequence), dtype=np.int64),
            "ref": list(result.sequence),
            "A": result.delta_matrix[:, 0],
            "C": result.delta_matrix[:, 1],
            "G": result.delta_matrix[:, 2],
            "T": result.delta_matrix[:, 3],
            "importance": result.importance,
        }
    )
    mut_df.to_csv(
        out_dir / f"mutagenesis_{result.safe_id}.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    result.motif_hits.to_csv(
        out_dir / f"hits_{result.safe_id}.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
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

    mut_df = pd.read_csv(mut_path, sep="\t")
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
    motifs: Sequence[MotifPWM] | None = None,
    scan_motifs: bool = True,
    pwm_rel_threshold: float = 0.75,
    min_abs_effect: float = 0.05,
) -> list[ISMResult]:
    """Run ISM (+ optional PWM motif scanning) on every sequence in a FASTA file."""
    records = read_fasta(fasta_path)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    eff_motifs = (
        list(motifs) if (motifs is not None) else (load_motifs(None) if scan_motifs else None)
    )

    used_ids: set[str] = set()
    results: list[ISMResult] = []
    for header, seq in records:
        base_id = sanitize_header(header)
        unique_id = base_id
        suffix = 2
        while unique_id in used_ids:
            unique_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(unique_id)

        res = compute_ism(
            ensemble=ensemble,
            sequence=seq,
            header=header,
            safe_id=unique_id,
            batch_size=batch_size,
            motifs=eff_motifs,
            scan_motifs=scan_motifs,
            pwm_rel_threshold=pwm_rel_threshold,
            min_abs_effect=min_abs_effect,
        )
        save_ism_result(res, out_root / unique_id)
        results.append(res)
    return results
