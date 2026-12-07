"""Pure-NumPy PWM TF motif parsers and ISM motif scanner (zero external binaries)."""

from __future__ import annotations

import importlib.resources as importlib_resources
import re
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from helixa.encoding import BASE_LUT, validate_dna_sequence

JASPAR_VERTEBRATES_CORE_MEME_URL: str = (
    "https://jaspar.elixir.no/download/data/2024/CORE/"
    "JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt"
)

_BASES = "ACGT"
_HIT_COLUMNS = [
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


@dataclass(frozen=True)
class MotifPWM:
    """Position probability matrix (W, 4) over A, C, G, T."""

    name: str
    alt_name: str
    matrix: np.ndarray
    consensus: str


def _consensus_from_matrix(mat: np.ndarray) -> str:
    idx = np.argmax(mat, axis=1)
    return "".join(_BASES[int(i)] for i in idx)


def _normalize_ppm(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] == 0:
        raise ValueError(f"Motif matrix must have shape (W, 4) with W >= 1, got {arr.shape}")
    row_sums = arr.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    return arr / row_sums


def parse_meme_text(text: str) -> list[MotifPWM]:
    """Parse MEME v4 motif text into a list of ``MotifPWM`` objects."""
    motifs: list[MotifPWM] = []
    lines = text.splitlines()
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].strip()
        if line.startswith("MOTIF "):
            parts = line.split()
            name = parts[1] if len(parts) >= 2 else f"MOTIF_{len(motifs)}"
            alt_name = parts[2] if len(parts) >= 3 else name
            i += 1
            while i < n and not lines[i].strip().startswith("letter-probability matrix"):
                if lines[i].strip().startswith("MOTIF "):
                    break
                i += 1
            if i >= n or not lines[i].strip().startswith("letter-probability matrix"):
                continue
            header_line = lines[i].strip()
            w_match = re.search(r"w=\s*(\d+)", header_line)
            expected_w = int(w_match.group(1)) if w_match else None
            i += 1
            rows: list[list[float]] = []
            while i < n:
                s = lines[i].strip()
                if not s:
                    if rows:
                        break
                    i += 1
                    continue
                if s.startswith(("MOTIF ", "URL ", "letter-probability")):
                    break
                tokens = s.split()
                if len(tokens) >= 4:
                    try:
                        vals = [
                            float(tokens[0]),
                            float(tokens[1]),
                            float(tokens[2]),
                            float(tokens[3]),
                        ]
                    except ValueError:
                        break
                    rows.append(vals)
                    if expected_w is not None and len(rows) >= expected_w:
                        i += 1
                        break
                else:
                    break
                i += 1
            if rows:
                mat = _normalize_ppm(np.array(rows, dtype=np.float64))
                motifs.append(
                    MotifPWM(
                        name=name,
                        alt_name=alt_name,
                        matrix=mat,
                        consensus=_consensus_from_matrix(mat),
                    )
                )
        else:
            i += 1
    return motifs


def load_meme_motifs(path: Path | str) -> list[MotifPWM]:
    """Load PWMs from a MEME v4 format motif file."""
    return parse_meme_text(Path(path).read_text(encoding="utf-8"))


def load_jaspar_motifs(path: Path | str) -> list[MotifPWM]:
    """Load PWMs from a JASPAR PFM format file (``>ID NAME`` + 4 A/C/G/T count rows)."""
    text = Path(path).read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    motifs: list[MotifPWM] = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith(">"):
            i += 1
            continue
        hdr_parts = lines[i][1:].strip().split()
        name = hdr_parts[0] if hdr_parts else f"JASPAR_{len(motifs)}"
        alt_name = hdr_parts[1] if len(hdr_parts) >= 2 else name
        i += 1
        row_map: dict[str, list[float]] = {}
        ordered_rows: list[list[float]] = []
        while i < len(lines) and not lines[i].startswith(">") and len(ordered_rows) < 4:
            ln = lines[i]
            base_char = ln[0].upper() if ln and ln[0].upper() in _BASES else None
            bracket_inner = ln[ln.find("[") + 1 : ln.rfind("]")] if "[" in ln and "]" in ln else ln
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", bracket_inner)]
            if nums:
                ordered_rows.append(nums)
                if base_char is not None:
                    row_map[base_char] = nums
            i += 1
        if len(ordered_rows) == 4:
            if all(b in row_map for b in _BASES):
                mat = np.array([row_map[b] for b in _BASES], dtype=np.float64).T
            else:
                mat = np.array(ordered_rows, dtype=np.float64).T
            ppm = _normalize_ppm(mat)
            motifs.append(
                MotifPWM(
                    name=name,
                    alt_name=alt_name,
                    matrix=ppm,
                    consensus=_consensus_from_matrix(ppm),
                )
            )
    return motifs


def load_motifs(path: Path | str | None = None) -> list[MotifPWM]:
    """Load TF motifs from MEME/JASPAR file, or the bundled core human promoter panel if None."""
    if path is None:
        resource = importlib_resources.files("helixa.resources").joinpath(
            "core_promoter_motifs.meme"
        )
        return parse_meme_text(resource.read_text(encoding="utf-8"))

    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(f"Motif database file not found: {fpath}")
    suffix = fpath.suffix.lower()
    if suffix in {".jaspar", ".pfm"}:
        return load_jaspar_motifs(fpath)
    text = fpath.read_text(encoding="utf-8")
    if "MEME version" in text or "letter-probability matrix" in text:
        return parse_meme_text(text)
    if text.lstrip().startswith(">"):
        return load_jaspar_motifs(fpath)
    raise ValueError(f"Unrecognized motif format in {fpath}; expected MEME v4 or JASPAR PFM.")


def _importance_from_deltas(seq: str, ism_deltas: np.ndarray) -> np.ndarray:
    arr = np.asarray(ism_deltas, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != len(seq):
            raise ValueError(f"Importance length {arr.shape[0]} != sequence length {len(seq)}")
        return arr
    if arr.ndim == 2 and arr.shape == (len(seq), 4):
        codes = BASE_LUT[np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)]
        imp = np.zeros(len(seq), dtype=np.float64)
        for i in range(len(seq)):
            c = int(codes[i])
            if c < 4:
                non_ref = np.delete(arr[i], c)
                imp[i] = -float(non_ref.mean())
            else:
                imp[i] = -float(arr[i].mean())
        return imp
    raise ValueError(
        f"Expected ism_deltas of shape ({len(seq)}, 4) or ({len(seq)},), got {arr.shape}"
    )


def scan_ism_with_motifs(
    sequence: str,
    ism_deltas: np.ndarray,
    motifs: Sequence[MotifPWM],
    pwm_rel_threshold: float = 0.75,
    min_abs_effect: float = 0.05,
    pseudocount: float = 0.01,
) -> pd.DataFrame:
    """Scan a sequence + ISM profile on both strands using vectorized pure-NumPy PWM scoring.

    Returns hits sorted by ``|ism_effect|`` descending, where ``ism_effect > 0`` indicates an
    activating motif (mutations reduce promoter activity) and ``ism_effect < 0`` indicates a
    repressive motif (mutations increase promoter activity).
    """
    seq = validate_dna_sequence(sequence).upper()
    seq_len = len(seq)
    importance = _importance_from_deltas(seq, ism_deltas)
    codes = BASE_LUT[np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)]
    imp_cumsum = np.concatenate([[0.0], np.cumsum(importance)])

    raw_hits: list[dict[str, Any]] = []
    for motif in motifs:
        w = int(motif.matrix.shape[0])
        if w > seq_len:
            continue
        ppm = motif.matrix + pseudocount
        ppm = ppm / ppm.sum(axis=1, keepdims=True)
        lo_fwd = np.log2(ppm / 0.25)
        lo_rev = lo_fwd[::-1, ::-1].copy()

        min_s = float(lo_fwd.min(axis=1).sum())
        max_s = float(lo_fwd.max(axis=1).sum())
        denom = max(max_s - min_s, 1e-8)

        windows = sliding_window_view(codes, w)  # (seq_len - w + 1, w)
        pos_idx = np.arange(w)
        win_effects = (imp_cumsum[w:] - imp_cumsum[:-w]) / float(w)

        motif_candidates: list[dict[str, Any]] = []
        for strand, lo_mat in (("+", lo_fwd), ("-", lo_rev)):
            lo_pad = np.concatenate([lo_mat, np.zeros((w, 1), dtype=np.float64)], axis=1)
            scores = lo_pad[pos_idx[None, :], windows].sum(axis=1)
            rel_scores = (scores - min_s) / denom
            hits_idx = np.flatnonzero(
                (rel_scores >= pwm_rel_threshold) & (np.abs(win_effects) >= min_abs_effect)
            )
            for st in hits_idx:
                s_int = int(st)
                e_int = s_int + w
                eff = float(win_effects[s_int])
                motif_candidates.append(
                    {
                        "motif": motif.name,
                        "alt_name": motif.alt_name,
                        "start": s_int,
                        "end": e_int,
                        "strand": strand,
                        "matched_seq": seq[s_int:e_int],
                        "pwm_score": float(scores[s_int]),
                        "pwm_rel_score": float(rel_scores[s_int]),
                        "ism_effect": eff,
                        "role": "activator" if eff >= 0.0 else "repressor",
                    }
                )

        # Deduplicate overlapping hits of the same motif by keeping highest |ism_effect| * rel_score
        motif_candidates.sort(
            key=lambda h: (
                abs(float(h["ism_effect"])) * float(h["pwm_rel_score"]),
                float(h["pwm_rel_score"]),
            ),
            reverse=True,
        )
        kept: list[dict[str, Any]] = []
        for cand in motif_candidates:
            cs, ce = int(cand["start"]), int(cand["end"])
            overlaps = any(not (ce <= int(k["start"]) or cs >= int(k["end"])) for k in kept)
            if not overlaps:
                kept.append(cand)
        raw_hits.extend(kept)

    if not raw_hits:
        return pd.DataFrame(columns=_HIT_COLUMNS)

    df = pd.DataFrame(raw_hits, columns=_HIT_COLUMNS)
    df = df.reindex(df["ism_effect"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )
    return df


def fetch_jaspar_human_core(
    output_path: Path | str,
    url: str = JASPAR_VERTEBRATES_CORE_MEME_URL,
    timeout: int = 120,
) -> Path:
    """Download the JASPAR CORE vertebrates non-redundant MEME motif database."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "helixa/0.1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dst.write_bytes(data)
    return dst
