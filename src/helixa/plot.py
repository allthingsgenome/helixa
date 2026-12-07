"""Publication-ready matplotlib visualizations for ISM profiles, motifs, and training runs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from helixa.ism import ISMResult

# Helixa brand palette (consistent with logo & GenLab visual family)
NAVY = "#11223A"
TEAL = "#0D7377"
TEAL_BRIGHT = "#14B8A6"
CORAL = "#E86A33"
SLATE_GRID = "#CBD5E1"
SLATE_TEXT = "#475569"

BASE_COLORS = {
    "A": "#0D9488",
    "C": "#1D4ED8",
    "G": "#D97706",
    "T": "#DC2626",
}

_MPL_READY = False
_HELIXA_DIV_CMAP: Any = None


def _get_mpl() -> tuple[Any, Any, Any, Any]:
    """Lazily initialize Agg matplotlib backend and return core plotting primitives."""
    global _MPL_READY
    import matplotlib

    if not _MPL_READY:
        matplotlib.use("Agg")
        _MPL_READY = True

    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.font_manager import FontProperties

    return plt, mcolors, PolyCollection, FontProperties


def _diverging_cmap() -> Any:
    global _HELIXA_DIV_CMAP
    if _HELIXA_DIV_CMAP is None:
        _, mcolors, _, _ = _get_mpl()
        _HELIXA_DIV_CMAP = mcolors.LinearSegmentedColormap.from_list(
            "helixa_div", [TEAL, "#F8FAFC", CORAL], N=256
        )
    return _HELIXA_DIV_CMAP


def _bar_poly_collection(
    poly_cls: Any, xs: np.ndarray, ys: np.ndarray, color: str, label: str
) -> Any:
    if xs.size > 0:
        half_w = 0.45
        verts = np.empty((xs.size, 4, 2), dtype=np.float64)
        verts[:, 0, 0] = xs - half_w
        verts[:, 0, 1] = 0.0
        verts[:, 1, 0] = xs + half_w
        verts[:, 1, 1] = 0.0
        verts[:, 2, 0] = xs + half_w
        verts[:, 2, 1] = ys
        verts[:, 3, 0] = xs - half_w
        verts[:, 3, 1] = ys
        poly_verts: Any = verts
    else:
        poly_verts = []
    return poly_cls(
        poly_verts,
        facecolors=color,
        edgecolors="none",
        alpha=0.88,
        label=label,
    )


def plot_ism(
    ism_dir_or_result: Path | str | ISMResult,
    output_path: Path | str | None = None,
    top_k_motifs: int = 8,
    dpi: int = 200,
    fmt: str = "pdf",
) -> Path:
    """Render a 3-panel publication ISM figure (importance + motifs, base track, 4xL heatmap)."""
    if isinstance(ism_dir_or_result, (str, Path)):
        from helixa.ism import load_ism_dir

        sdir = Path(ism_dir_or_result)
        res = load_ism_dir(sdir)
        default_out = sdir / f"ism_{res.safe_id}.{fmt}"
    else:
        res = ism_dir_or_result
        default_out = Path(f"ism_{res.safe_id}.{fmt}")

    out_p = Path(output_path) if output_path is not None else default_out
    out_p.parent.mkdir(parents=True, exist_ok=True)

    plt, _, PolyCollection, FontProperties = _get_mpl()

    seq = res.sequence
    seq_len = len(seq)
    x = np.arange(seq_len, dtype=np.float64)
    imp = res.importance
    deltas = res.delta_matrix

    fig_w = float(np.clip(seq_len * 0.055 + 4.5, 9.0, 18.0))
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(fig_w, 7.6),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.2, 1.35], "hspace": 0.16},
    )
    fig.patch.set_facecolor("white")

    # ---- Panel 1: Nucleotide importance profile + top TF motif spans ----
    ax0 = axes[0]
    ax0.set_facecolor("white")
    pos_mask = imp > 0.0
    neg_mask = imp < 0.0
    ax0.add_collection(
        _bar_poly_collection(PolyCollection, x[pos_mask], imp[pos_mask], TEAL, "Activator")
    )
    ax0.add_collection(
        _bar_poly_collection(PolyCollection, x[neg_mask], imp[neg_mask], CORAL, "Repressor")
    )
    ax0.axhline(0.0, color=NAVY, linewidth=0.8, alpha=0.7)

    max_abs_imp = max(float(np.max(np.abs(imp))) if seq_len > 0 else 0.1, 1e-3)
    ax0.set_ylim(-max_abs_imp * 1.28, max_abs_imp * 1.55)

    if top_k_motifs > 0 and not res.motif_hits.empty:
        top_hits = res.motif_hits.head(top_k_motifs)
        pos_tiers = [1.12, 1.29, 1.45]
        neg_tiers = [-1.08, -1.22]
        placed_pos: list[tuple[float, float, int]] = []
        placed_neg: list[tuple[float, float, int]] = []
        min_dx = max(seq_len * 0.10, 8.0)

        for hit in top_hits.itertuples(index=False):
            st = int(hit.start)
            en = int(hit.end)
            eff = float(hit.ism_effect)
            strand = str(hit.strand)
            label_name = str(hit.alt_name)
            span_color = TEAL_BRIGHT if eff >= 0.0 else CORAL
            ax0.axvspan(st - 0.5, en - 0.5, color=span_color, alpha=0.14, zorder=0)
            cx = 0.5 * (st + en - 1)

            if eff >= 0.0:
                chosen_tier = 0
                for t_idx in range(len(pos_tiers)):
                    if all(abs(cx - px) > min_dx or pt != t_idx for px, _, pt in placed_pos):
                        chosen_tier = t_idx
                        break
                else:
                    chosen_tier = len(placed_pos) % len(pos_tiers)
                placed_pos.append((cx, cx, chosen_tier))
                y_pos = max_abs_imp * pos_tiers[chosen_tier]
            else:
                chosen_tier = 0
                for t_idx in range(len(neg_tiers)):
                    if all(abs(cx - px) > min_dx or pt != t_idx for px, _, pt in placed_neg):
                        chosen_tier = t_idx
                        break
                else:
                    chosen_tier = len(placed_neg) % len(neg_tiers)
                placed_neg.append((cx, cx, chosen_tier))
                y_pos = max_abs_imp * neg_tiers[chosen_tier]

            ax0.text(
                cx,
                y_pos,
                f"{label_name} ({strand})",
                ha="center",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color=NAVY,
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": span_color,
                    "alpha": 0.92,
                },
            )

    ax0.set_ylabel("Importance\n(-mean Δ activity)", fontsize=9.5, color=NAVY, fontweight="bold")
    title_hdr = res.header if len(res.header) <= 72 else res.header[:69] + "..."
    ax0.set_title(
        f"{title_hdr}   |   WT pred = {res.ref_activity:.3f} (L = {seq_len} bp)",
        fontsize=11.0,
        color=NAVY,
        fontweight="bold",
        loc="left",
        pad=14,
        parse_math=False,
    )
    ax0.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        frameon=False,
        fontsize=8.5,
        ncol=2,
    )
    ax0.grid(axis="y", color=SLATE_GRID, linestyle="--", linewidth=0.6, alpha=0.7)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # ---- Panel 2: Base-pair contribution sequence track ----
    ax1 = axes[1]
    ax1.set_facecolor("white")
    ax1.axhline(0.0, color=NAVY, linewidth=0.7, alpha=0.6)
    ax1.plot(x, imp, color=NAVY, linewidth=0.75, alpha=0.35)
    ax1.set_ylim(-max_abs_imp * 1.25, max_abs_imp * 1.25)

    # Render colored base glyphs at readable density
    if seq_len <= 140:
        draw_positions = list(range(seq_len))
        base_fs = 7.5 if seq_len <= 80 else 6.0
    else:
        top_n = min(60, seq_len)
        draw_positions = sorted(np.argsort(np.abs(imp))[-top_n:].tolist())
        base_fs = 6.5

    base_fp = FontProperties(family="monospace", weight="bold", size=base_fs)
    for pos in draw_positions:
        b = seq[pos]
        val = float(imp[pos])
        ax1.text(
            pos,
            val,
            b,
            ha="center",
            va="bottom" if val >= 0.0 else "top",
            fontproperties=base_fp,
            color=BASE_COLORS.get(b, SLATE_TEXT),
        )

    ax1.set_ylabel("Base\ntrack", fontsize=9.5, color=NAVY, fontweight="bold")
    ax1.grid(axis="y", color=SLATE_GRID, linestyle="--", linewidth=0.6, alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---- Panel 3: 4 x L mutation delta heatmap ----
    ax2 = axes[2]
    vmax = max(float(np.max(np.abs(deltas))) if deltas.size > 0 else 0.1, 1e-3)
    im = ax2.imshow(
        deltas.T,
        aspect="auto",
        cmap=_diverging_cmap(),
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
    )
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels(["A", "C", "G", "T"], fontsize=9.0, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Mutant\nbase", fontsize=9.5, color=NAVY, fontweight="bold")
    ax2.set_xlabel(
        "Position along sequence (0-based bp)", fontsize=9.5, color=NAVY, fontweight="bold"
    )
    ax2.set_xlim(-0.5, seq_len - 0.5)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.015)
    cbar.set_label("Δ activity (mut - WT)", fontsize=9.0, color=NAVY)

    fig.savefig(out_p, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def plot_training_curves(
    history: Sequence[dict[str, Any]],
    output_path: Path | str,
    dpi: int = 180,
) -> Path:
    """Plot per-epoch training loss and validation Pearson r / RMSE."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt, _, _, _ = _get_mpl()
    epochs = [int(h["epoch"]) for h in history]
    train_loss = [float(h["train_loss"]) for h in history]
    val_r = [float(h.get("val_pearson_r", float("nan"))) for h in history]
    val_rmse = [float(h.get("val_rmse", float("nan"))) for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fig.patch.set_facecolor("white")

    ax1.plot(epochs, train_loss, marker="o", color=NAVY, linewidth=2.0, label="Train Loss")
    ax1.set_title("Training Loss per Epoch", fontsize=11.0, color=NAVY, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=9.5, color=NAVY)
    ax1.set_ylabel("Hybrid SmoothL1 + Corr Loss", fontsize=9.5, color=NAVY)
    ax1.grid(True, color=SLATE_GRID, linestyle="--", linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(epochs, val_r, marker="o", color=TEAL, linewidth=2.0, label="Val Pearson r")
    ax2.set_title("Validation Metrics per Epoch", fontsize=11.0, color=NAVY, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=9.5, color=NAVY)
    ax2.set_ylabel("Pearson r", fontsize=9.5, color=TEAL, fontweight="bold")
    ax2.grid(True, color=SLATE_GRID, linestyle="--", linewidth=0.6)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        epochs, val_rmse, marker="s", linestyle="--", color=CORAL, linewidth=1.8, label="Val RMSE"
    )
    ax2_r.set_ylabel("RMSE", fontsize=9.5, color=CORAL, fontweight="bold")
    ax2_r.spines["top"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_p, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def plot_validation_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict[str, float],
    title: str,
    output_path: Path | str,
    dpi: int = 180,
) -> Path:
    """Render a density/hexbin scatter plot of observed vs. predicted promoter activity."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt, _, _, _ = _get_mpl()

    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]

    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    fig.patch.set_facecolor("white")

    if len(yt) >= 500:
        hb = ax.hexbin(yt, yp, gridsize=55, cmap="YlGnBu", mincnt=1, bins="log")
        cbar = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("log10(count)", fontsize=8.5, color=NAVY)
    else:
        ax.scatter(yt, yp, s=16, alpha=0.65, color=TEAL, edgecolors="none")

    if len(yt) > 0:
        lo = float(min(np.min(yt), np.min(yp)))
        hi = float(max(np.max(yt), np.max(yp)))
        pad = max(0.05 * (hi - lo), 0.2)
        ax.plot(
            [lo - pad, hi + pad], [lo - pad, hi + pad], linestyle="--", color=CORAL, linewidth=1.4
        )
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)

    r_val = metrics.get("pearson_r", float("nan"))
    rho_val = metrics.get("spearman_r", float("nan"))
    rmse_val = metrics.get("rmse", float("nan"))
    r2_val = metrics.get("r2", float("nan"))
    slope_val = metrics.get("cal_slope", float("nan"))
    ann = (
        f"n = {len(yt):,}\n"
        f"r = {r_val:.4f}\n"
        f"ρ = {rho_val:.4f}\n"
        f"RMSE = {rmse_val:.4f}\n"
        f"R² = {r2_val:.4f}\n"
        f"slope = {slope_val:.3f}"
    )
    ax.text(
        0.04,
        0.96,
        ann,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.0,
        color=NAVY,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": SLATE_GRID,
            "alpha": 0.92,
        },
    )

    ax.set_title(title, fontsize=11.0, color=NAVY, fontweight="bold", pad=8)
    ax.set_xlabel("Observed activity (Log2RPM)", fontsize=9.5, color=NAVY, fontweight="bold")
    ax.set_ylabel("Predicted activity (Log2RPM)", fontsize=9.5, color=NAVY, fontweight="bold")
    ax.grid(True, color=SLATE_GRID, linestyle="--", linewidth=0.6, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_p, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p
