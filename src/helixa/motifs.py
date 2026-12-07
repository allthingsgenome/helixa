"""Pure-NumPy PWM TF motif parsers and ISM motif scanner (zero external binaries)."""

from __future__ import annotations

import functools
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

from helixa.encoding import _BASE_BYTES_TABLE, validate_dna_sequence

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

_COMPILED_CACHE_MAX = 8
_COMPILED_READONLY_CACHE: dict[
    tuple[tuple[tuple[int, str, str], ...], float], CompiledMotifSet
] = {}


@dataclass(frozen=True)
class MotifPWM:
    """Position probability matrix (W, 4) over A, C, G, T."""

    name: str
    alt_name: str
    matrix: np.ndarray
    consensus: str


@dataclass(frozen=True)
class _CompiledWidthGroup:
    width: int
    motif_indices: tuple[int, ...]
    names: tuple[str, ...]
    alt_names: tuple[str, ...]
    w_mat: np.ndarray  # shape (4 * w, 2 * M_w), float64 contiguous
    min_s: np.ndarray  # shape (1, 2 * M_w), float64
    denom: np.ndarray  # shape (1, 2 * M_w), float64


@dataclass(frozen=True)
class CompiledMotifSet:
    """Precomputed width-grouped log-odds matrices for BLAS ``dgemm`` PWM scanning."""

    pseudocount: float
    groups: tuple[_CompiledWidthGroup, ...]


def compile_motifs(
    motifs: Sequence[MotifPWM], pseudocount: float = 0.01
) -> CompiledMotifSet:
    """Precompile a motif collection into width-grouped log-odds matrices for fast scanning."""
    by_width: dict[int, list[tuple[int, MotifPWM]]] = {}
    for m_idx, motif in enumerate(motifs):
        w = int(motif.matrix.shape[0])
        by_width.setdefault(w, []).append((m_idx, motif))

    groups: list[_CompiledWidthGroup] = []
    for w, entries in by_width.items():
        m_cnt = len(entries)
        w_mat = np.empty((4 * w, 2 * m_cnt), dtype=np.float64)
        min_s = np.empty((1, 2 * m_cnt), dtype=np.float64)
        denom = np.empty((1, 2 * m_cnt), dtype=np.float64)
        motif_indices: list[int] = []
        names: list[str] = []
        alt_names: list[str] = []

        for j, (m_idx, motif) in enumerate(entries):
            ppm = motif.matrix + pseudocount
            ppm = ppm / ppm.sum(axis=1, keepdims=True)
            lo_fwd = np.log2(ppm / 0.25)
            lo_rev = lo_fwd[::-1, ::-1]
            mn = float(lo_fwd.min(axis=1).sum())
            mx = float(lo_fwd.max(axis=1).sum())
            dn = max(mx - mn, 1e-8)

            # Store (4, w) transposed so sliding_window_view(oh, w, axis=0) matches without copy
            w_mat[:, 2 * j] = lo_fwd.T.reshape(4 * w)
            w_mat[:, 2 * j + 1] = lo_rev.T.reshape(4 * w)
            min_s[0, 2 * j] = mn
            min_s[0, 2 * j + 1] = mn
            denom[0, 2 * j] = dn
            denom[0, 2 * j + 1] = dn
            motif_indices.append(m_idx)
            names.append(motif.name)
            alt_names.append(motif.alt_name)

        groups.append(
            _CompiledWidthGroup(
                width=w,
                motif_indices=tuple(motif_indices),
                names=tuple(names),
                alt_names=tuple(alt_names),
                w_mat=np.ascontiguousarray(w_mat, dtype=np.float64),
                min_s=min_s,
                denom=denom,
            )
        )
    return CompiledMotifSet(pseudocount=float(pseudocount), groups=tuple(groups))


def _get_or_compile_motifs(
    motifs: Sequence[MotifPWM] | CompiledMotifSet, pseudocount: float
) -> CompiledMotifSet:
    if isinstance(motifs, CompiledMotifSet):
        if motifs.pseudocount == float(pseudocount):
            return motifs
        raise ValueError(
            f"CompiledMotifSet was compiled with pseudocount={motifs.pseudocount}, "
            f"but scan_ism_with_motifs received pseudocount={pseudocount}."
        )
    if motifs and all(not m.matrix.flags.writeable for m in motifs):
        cache_key = (
            tuple((id(m.matrix), m.name, m.alt_name) for m in motifs),
            float(pseudocount),
        )
        cached = _COMPILED_READONLY_CACHE.get(cache_key)
        if cached is not None:
            return cached
        compiled = compile_motifs(motifs, pseudocount=pseudocount)
        if len(_COMPILED_READONLY_CACHE) >= _COMPILED_CACHE_MAX:
            _COMPILED_READONLY_CACHE.clear()
        _COMPILED_READONLY_CACHE[cache_key] = compiled
        return compiled
    return compile_motifs(motifs, pseudocount=pseudocount)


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


def parse_jaspar_text(text: str) -> list[MotifPWM]:
    """Parse JASPAR PFM format text (``>ID NAME`` + 4 A/C/G/T count rows) into ``MotifPWM``s."""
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
            nums = [
                float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", bracket_inner)
            ]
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


def load_jaspar_motifs(path: Path | str) -> list[MotifPWM]:
    """Load PWMs from a JASPAR PFM format file (``>ID NAME`` + 4 A/C/G/T count rows)."""
    return parse_jaspar_text(Path(path).read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def _load_bundled_motifs_cached() -> tuple[MotifPWM, ...]:
    resource = importlib_resources.files("helixa.resources").joinpath("core_promoter_motifs.meme")
    motifs = parse_meme_text(resource.read_text(encoding="utf-8"))
    for m in motifs:
        m.matrix.setflags(write=False)
    return tuple(motifs)


def load_motifs(path: Path | str | None = None) -> list[MotifPWM]:
    """Load TF motifs from MEME/JASPAR file, or the bundled core human promoter panel if None."""
    if path is None:
        return list(_load_bundled_motifs_cached())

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
        return parse_jaspar_text(text)
    raise ValueError(f"Unrecognized motif format in {fpath}; expected MEME v4 or JASPAR PFM.")


def _importance_from_deltas(
    seq: str, ism_deltas: np.ndarray, codes: np.ndarray | None = None
) -> np.ndarray:
    arr = np.asarray(ism_deltas, dtype=np.float64)
    seq_len = len(seq)
    if arr.ndim == 1:
        if arr.shape[0] != seq_len:
            raise ValueError(f"Importance length {arr.shape[0]} != sequence length {seq_len}")
        return arr
    if arr.ndim == 2 and arr.shape == (seq_len, 4):
        if codes is None:
            codes = np.frombuffer(
                seq.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE),
                dtype=np.uint8,
            )
        valid = codes < 4
        ref_vals = np.where(valid, arr[np.arange(seq_len), np.minimum(codes, 3)], 0.0)
        return -(arr.sum(axis=1) - ref_vals) / np.where(valid, 3.0, 4.0)
    raise ValueError(
        f"Expected ism_deltas of shape ({seq_len}, 4) or ({seq_len},), got {arr.shape}"
    )


def scan_ism_with_motifs(
    sequence: str,
    ism_deltas: np.ndarray,
    motifs: Sequence[MotifPWM] | CompiledMotifSet,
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
    codes = np.frombuffer(
        seq.encode("ascii", errors="replace").translate(_BASE_BYTES_TABLE),
        dtype=np.uint8,
    )
    importance = _importance_from_deltas(seq, ism_deltas, codes=codes)
    compiled = _get_or_compile_motifs(motifs, pseudocount=pseudocount)
    if not compiled.groups:
        return pd.DataFrame(columns=_HIT_COLUMNS)

    imp_cumsum = np.empty(seq_len + 1, dtype=np.float64)
    imp_cumsum[0] = 0.0
    np.cumsum(importance, out=imp_cumsum[1:])

    oh = np.zeros((seq_len, 4), dtype=np.float64)
    valid_pos = codes < 4
    oh[valid_pos, codes[valid_pos]] = 1.0

    # Each surviving hit tuple:
    # (-abs(eff), motif_idx, kept_order, name, alt_name, start, end, strand, pwm_score, rel, eff)
    surviving: list[
        tuple[float, int, int, str, str, int, int, str, float, float, float]
    ] = []

    for grp in compiled.groups:
        w = grp.width
        if w > seq_len:
            continue
        win_effects = (imp_cumsum[w:] - imp_cumsum[:-w]) / float(w)
        active = np.flatnonzero(np.abs(win_effects) >= min_abs_effect)
        if active.size == 0:
            continue

        active_eff = win_effects[active]
        win_oh = sliding_window_view(oh, w, axis=0)[active].reshape(active.size, 4 * w)
        scores = win_oh @ grp.w_mat
        rel_scores = (scores - grp.min_s) / grp.denom
        hit_rows, hit_cols = np.nonzero(rel_scores >= pwm_rel_threshold)
        if hit_rows.size == 0:
            continue

        # Bucket candidate hits per local motif index
        buckets: dict[int, list[tuple[float, float, int, int, float, float]]] = {}
        active_list = active.tolist()
        eff_list = active_eff.tolist()
        for r_i, c_i in zip(hit_rows.tolist(), hit_cols.tolist(), strict=True):
            j = c_i >> 1
            strand_rank = c_i & 1
            s_int = active_list[r_i]
            eff = eff_list[r_i]
            rel = float(rel_scores[r_i, c_i])
            sc = float(scores[r_i, c_i])
            cand = (-(abs(eff) * rel), -rel, strand_rank, s_int, sc, eff)
            b_list = buckets.get(j)
            if b_list is None:
                buckets[j] = [cand]
            else:
                b_list.append(cand)

        for j, cands in buckets.items():
            cands.sort()
            kept_starts: list[int] = []
            m_idx = grp.motif_indices[j]
            m_name = grp.names[j]
            m_alt = grp.alt_names[j]
            for _, neg_rel, strand_rank, s_int, sc, eff in cands:
                if all(abs(s_int - ks) >= w for ks in kept_starts):
                    kept_order = len(kept_starts)
                    kept_starts.append(s_int)
                    surviving.append(
                        (
                            -abs(eff),
                            m_idx,
                            kept_order,
                            m_name,
                            m_alt,
                            s_int,
                            s_int + w,
                            "+" if strand_rank == 0 else "-",
                            sc,
                            -neg_rel,
                            eff,
                        )
                    )

    if not surviving:
        return pd.DataFrame(columns=_HIT_COLUMNS)

    surviving.sort(key=lambda h: (h[0], h[1], h[2]))
    records: list[dict[str, Any]] = [
        {
            "motif": name,
            "alt_name": alt_name,
            "start": s_int,
            "end": e_int,
            "strand": strand,
            "matched_seq": seq[s_int:e_int],
            "pwm_score": sc,
            "pwm_rel_score": rel,
            "ism_effect": eff,
            "role": "activator" if eff >= 0.0 else "repressor",
        }
        for _, _, _, name, alt_name, s_int, e_int, strand, sc, rel, eff in surviving
    ]
    return pd.DataFrame(records, columns=_HIT_COLUMNS)


def fetch_jaspar_human_core(
    output_path: Path | str,
    url: str = JASPAR_VERTEBRATES_CORE_MEME_URL,
    timeout: int = 120,
) -> Path:
    """Download the JASPAR CORE vertebrates non-redundant MEME motif database."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "helixa/0.1.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dst.write_bytes(data)
    return dst
