"""Generate 6 publication-grade 300 DPI figures for the COMP0036 EPL study.

All numbers are loaded programmatically from ``final_non_elo_study/outputs/``
and computed via ``src.eval`` (zero hard-coded metrics).

Usage:
    python -m src.plots
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from src.config import OUTPUT_DIR
from src.eval import ece_multiclass

FIGURES_DIR: Path = OUTPUT_DIR / "figures"

# Colorblind-safe Okabe-Ito inspired palette
OKABE_ITO: dict[str, str] = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "teal": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "navy": "#1F3B6D",
    "slate": "#5A6577",
    "grey": "#8C96A0",
    "light_grey": "#E5E9F0",
    "dark": "#1E242B",
}

GROUP_COLORS: dict[str, str] = {
    "P_xg": "#0072B2",        # Blue
    "P_tm": "#E69F00",        # Orange
    "P_pagerank": "#CC79A7",  # Reddish Purple
    "P_fans": "#009E73",      # Bluish Green
    "P_mgr": "#D55E00",       # Vermillion
    "P_weather": "#56B4E9",   # Sky Blue
    "P_rest": "#8C564B",      # Warm Brown
    "P_travel": "#6C757D",    # Slate Grey
    "P_elo": "#343A40",       # Charcoal
}

GROUP_LABELS: dict[str, str] = {
    "P_xg": "P_xg (Expected Goals)",
    "P_tm": "P_tm (Squad Value)",
    "P_pagerank": "P_pagerank (PageRank)",
    "P_fans": "P_fans (Attendance/Fans)",
    "P_mgr": "P_mgr (Manager)",
    "P_weather": "P_weather (Weather/Pitch)",
    "P_rest": "P_rest (Rest/Congestion)",
    "P_travel": "P_travel (Travel/OSRM)",
    "P_elo": "P_elo (Goal-Based Elo)",
}

MODEL_SHORT_LABELS: dict[str, str] = {
    "MAIN_NO_ELO_LR": "Main Non-Elo (LR)",
    "CLEAN_NO_ELO_NO_PR_LR": "Clean Non-Elo No-PR (LR)",
    "BENCH_ELO_ONLY_LR": "Goal-Elo Only (LR)",
    "MAIN_NO_ELO_GBDT": "Main Non-Elo (GBDT)",
    "CLEAN_NO_ELO_NO_PR_GBDT": "Clean Non-Elo No-PR (GBDT)",
    "BENCH_ELO_ONLY_GBDT": "Goal-Elo Only (GBDT)",
    "FRQ": "Empirical Freq. (FRQ)",
    "UNI": "Uniform 1/3 (UNI)",
}

MODEL_COLORS: dict[str, str] = {
    "MAIN_NO_ELO_LR": OKABE_ITO["blue"],
    "CLEAN_NO_ELO_NO_PR_LR": OKABE_ITO["teal"],
    "BENCH_ELO_ONLY_LR": OKABE_ITO["vermillion"],
    "MAIN_NO_ELO_GBDT": OKABE_ITO["navy"],
    "CLEAN_NO_ELO_NO_PR_GBDT": "#2A7B6F",
    "BENCH_ELO_ONLY_GBDT": OKABE_ITO["orange"],
    "FRQ": OKABE_ITO["slate"],
    "UNI": OKABE_ITO["grey"],
}


def _configure_style() -> None:
    """Apply clean publication-grade typography and axis defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.labelweight": "bold",
            "axes.edgecolor": "#4A5568",
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E0",
            "legend.framealpha": 0.94,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "grid.linestyle": "--",
        }
    )


def _format_p(p: float) -> str:
    if p < 1e-4:
        return "p < 0.0001"
    if p < 0.001:
        return f"p = {p:.4f}"
    return f"p = {p:.3f}" if p >= 0.01 else f"p = {p:.4f}"


def _p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def plot_fig1_model_comparison(output_dir: Path = OUTPUT_DIR, fig_dir: Path = FIGURES_DIR) -> Path:
    """Figure 1: Diverging Delta-RPS vs same-family Elo (with 95% block bootstrap CI) + absolute RPS."""
    mc = pd.read_csv(output_dir / "model_comparison.csv")
    sig = pd.read_csv(output_dir / "significance_tests.csv")
    sig_rps = sig[sig["metric"] == "rps"].copy()

    # Lookup (model_a, model_b) -> row
    sig_map: dict[tuple[str, str], pd.Series] = {
        (str(r["model_a"]), str(r["model_b"])): r for _, r in sig_rps.iterrows()
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 5.6), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.34)

    # --- Panel A: Diverging Delta-RPS vs same-family BENCH_ELO_ONLY ---
    rows_a = [
        ("MAIN_NO_ELO_LR", "BENCH_ELO_ONLY_LR", "LR"),
        ("CLEAN_NO_ELO_NO_PR_LR", "BENCH_ELO_ONLY_LR", "LR"),
        ("BENCH_ELO_ONLY_LR", "BENCH_ELO_ONLY_LR", "LR"),
        ("MAIN_NO_ELO_GBDT", "BENCH_ELO_ONLY_GBDT", "GBDT"),
        ("CLEAN_NO_ELO_NO_PR_GBDT", "BENCH_ELO_ONLY_GBDT", "GBDT"),
        ("BENCH_ELO_ONLY_GBDT", "BENCH_ELO_ONLY_GBDT", "GBDT"),
    ]
    y_pos = np.array([5.4, 4.4, 3.4, 2.0, 1.0, 0.0])

    # Shade favorable region (Delta-RPS < 0 = outperforms Elo)
    ax1.axvspan(-0.0092, 0.0, color="#EBF8FF", alpha=0.65, zorder=0)
    ax1.axvline(0.0, color=OKABE_ITO["vermillion"], linestyle="--", linewidth=1.35, zorder=2)
    ax1.axhline(2.7, color="#CBD5E0", linestyle="-", linewidth=0.9, zorder=1)

    for idx, (m_key, bench_key, fam) in enumerate(rows_a):
        y = y_pos[idx]
        color = MODEL_COLORS[m_key]
        if m_key == bench_key:
            ax1.scatter(
                [0.0],
                [y],
                color=color,
                marker="D",
                s=68,
                zorder=5,
                edgecolor="white",
                linewidth=0.9,
            )
            ax1.text(
                0.00025,
                y,
                "Benchmark ref. (ΔRPS = 0.0000)",
                va="center",
                ha="left",
                fontsize=8.6,
                color=OKABE_ITO["slate"],
                style="italic",
            )
        else:
            r = sig_map[(m_key, bench_key)]
            diff = float(r["mean_diff"])
            lo = float(r["boot_ci_low"])
            hi = float(r["boot_ci_high"])
            dm_p = float(r["dm_p_value"])

            # Horizontal bar from 0 to diff + 95% bootstrap CI
            ax1.hlines(y, 0.0, diff, color=color, linewidth=3.4, alpha=0.35, zorder=3)
            ax1.errorbar(
                diff,
                y,
                xerr=[[diff - lo], [hi - diff]],
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=1.8,
                capsize=4.5,
                capthick=1.6,
                markersize=7.8,
                markeredgecolor="white",
                markeredgewidth=0.9,
                zorder=5,
            )
            label_txt = f"{diff:+.5f}  (DM {_format_p(dm_p)})"
            ax1.text(
                0.00025,
                y,
                label_txt,
                va="center",
                ha="left",
                fontsize=8.7,
                fontweight="bold",
                color=OKABE_ITO["dark"],
            )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([MODEL_SHORT_LABELS[m] for m, _, _ in rows_a], fontsize=9.4)
    ax1.set_xlim(-0.0088, 0.0056)
    ax1.set_ylim(-0.65, 6.15)
    ax1.set_xlabel("ΔRPS vs. Same-Family Goal-Based Elo (95% 28-Day Block Bootstrap CI)")
    ax1.set_title("A. Relative Performance vs. Matched Elo Benchmark")
    ax1.grid(axis="x", zorder=0)

    # Family tags on left-top of each block
    ax1.text(
        -0.00855, 5.82, "Linear (L2 Logistic Regression)", fontsize=8.5,
        fontweight="bold", color=OKABE_ITO["blue"], ha="left",
    )
    ax1.text(
        -0.00855, 2.42, "Non-Linear (HistGradientBoosting)", fontsize=8.5,
        fontweight="bold", color=OKABE_ITO["navy"], ha="left",
    )
    ax1.text(
        -0.0044, -0.52, "← Outperforms Goal-Based Elo (Lower RPS)",
        fontsize=8.3, color=OKABE_ITO["blue"], ha="center", fontweight="bold",
    )

    # --- Panel B: Absolute 8-Fold OOF RPS (including ex-COVID markers & FRQ/UNI) ---
    mc_sorted = mc.sort_values("rps", ascending=True).reset_index(drop=True)
    y_b = np.arange(len(mc_sorted))[::-1]
    colors_b = [MODEL_COLORS[m] for m in mc_sorted["model_key"]]

    bars = ax2.barh(
        y_b,
        mc_sorted["rps"],
        height=0.62,
        color=colors_b,
        alpha=0.88,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    # Overlay ex-COVID 2020/21 RPS as crisp white-filled diamonds
    ax2.scatter(
        mc_sorted["rps_ex_covid"],
        y_b,
        marker="D",
        s=34,
        facecolor="white",
        edgecolor=OKABE_ITO["dark"],
        linewidth=1.1,
        zorder=5,
        label="Ex-COVID (excl. 2020/21)",
    )

    elo_lr_rps = float(mc.loc[mc["model_key"] == "BENCH_ELO_ONLY_LR", "rps"].iloc[0])
    best_rps = float(mc_sorted["rps"].iloc[0])
    ax2.axvline(elo_lr_rps, color=OKABE_ITO["vermillion"], linestyle="--", linewidth=1.15, alpha=0.85, zorder=2)
    ax2.axvline(best_rps, color=OKABE_ITO["blue"], linestyle=":", linewidth=1.15, alpha=0.85, zorder=2)

    for idx, row in mc_sorted.iterrows():
        y = y_b[idx]
        rps_val = float(row["rps"])
        acc_pct = 100.0 * float(row["accuracy"])
        ax2.text(
            rps_val + 0.0008,
            y,
            f"{rps_val:.4f} ({acc_pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if idx == 0 else "normal",
            color=OKABE_ITO["dark"],
        )

    ax2.set_yticks(y_b)
    ax2.set_yticklabels([MODEL_SHORT_LABELS[m] for m in mc_sorted["model_key"]], fontsize=9.2)
    ax2.set_xlim(0.188, 0.256)
    ax2.set_ylim(-0.75, len(mc_sorted) - 0.35)
    ax2.set_xlabel("8-Fold Walk-Forward OOF RPS (2018/19–2025/26, N = 3,040)")
    ax2.set_title("B. Absolute OOF RPS & Top-1 Accuracy (Lower RPS = Better)")
    ax2.grid(axis="x", zorder=0)
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Non-Elo Models Significantly Outperform Goal-Based Elo at a 40-Day Forecast Horizon",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
        color=OKABE_ITO["dark"],
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig1_model_comparison_rps.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_logo_ablation(output_dir: Path = OUTPUT_DIR, fig_dir: Path = FIGURES_DIR) -> Path:
    """Figure 2: Two-panel LOGO ablation (LR & GBDT) + Single-Group standalone RPS ranking."""
    logo = pd.read_csv(output_dir / "logo_ablation.csv")
    sg = pd.read_csv(output_dir / "single_group_ablation.csv")
    mc = pd.read_csv(output_dir / "model_comparison.csv")

    logo_main = logo[logo["regime"] == "MAIN_NO_ELO"].copy()
    # Order groups by mean delta_rps across LR and GBDT (descending)
    grp_order = (
        logo_main.groupby("removed_group")["delta_rps"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.8, 6.0), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.subplots_adjust(wspace=0.36)

    # --- Panel A: LOGO Delta-RPS (ablated - full) with 95% bootstrap CIs ---
    y_base = np.arange(len(grp_order))[::-1]
    offsets = {"MAIN_NO_ELO_LR": 0.16, "MAIN_NO_ELO_GBDT": -0.16}
    markers = {"MAIN_NO_ELO_LR": "o", "MAIN_NO_ELO_GBDT": "s"}
    labels_m = {
        "MAIN_NO_ELO_LR": "MAIN_NO_ELO (LR)",
        "MAIN_NO_ELO_GBDT": "MAIN_NO_ELO (GBDT)",
    }

    ax1.axvspan(0.0, 0.0065, color="#F0FFF4", alpha=0.55, zorder=0)
    ax1.axvline(0.0, color=OKABE_ITO["dark"], linestyle="--", linewidth=1.1, zorder=2)

    for m_key in ("MAIN_NO_ELO_LR", "MAIN_NO_ELO_GBDT"):
        sub = logo_main[logo_main["model_key"] == m_key].set_index("removed_group")
        ys = y_base + offsets[m_key]
        diffs = np.array([float(sub.loc[g, "delta_rps"]) for g in grp_order])
        lows = np.array([float(sub.loc[g, "boot_ci_low"]) for g in grp_order])
        highs = np.array([float(sub.loc[g, "boot_ci_high"]) for g in grp_order])
        pvals = np.array([float(sub.loc[g, "dm_p_value"]) for g in grp_order])

        ax1.errorbar(
            diffs,
            ys,
            xerr=[diffs - lows, highs - diffs],
            fmt=markers[m_key],
            color=MODEL_COLORS[m_key],
            ecolor=MODEL_COLORS[m_key],
            elinewidth=1.6,
            capsize=3.5,
            markersize=6.8,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=labels_m[m_key],
            zorder=4,
        )
        for i, (d, hi, pv) in enumerate(zip(diffs, highs, pvals)):
            stars = _p_stars(pv)
            if stars:
                x_txt = hi + 0.00018 if d >= 0 else lows[i] - 0.00018
                ha_txt = "left" if d >= 0 else "right"
                ax1.text(
                    x_txt,
                    ys[i],
                    f"{d:+.4f}{stars}",
                    va="center",
                    ha=ha_txt,
                    fontsize=8.2,
                    fontweight="bold",
                    color=MODEL_COLORS[m_key],
                )

    ax1.set_yticks(y_base)
    ax1.set_yticklabels([GROUP_LABELS[g] for g in grp_order], fontsize=9.2)
    ax1.set_xlim(-0.0024, 0.0068)
    ax1.set_ylim(-0.75, len(grp_order) - 0.35)
    ax1.set_xlabel("LOGO ΔRPS = RPS(ablated) − RPS(full)  [> 0 means pillar helps]")
    ax1.set_title("A. Leave-One-Group-Out Ablation (95% Bootstrap CI)")
    ax1.grid(axis="x", zorder=0)
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.38))
    ax1.text(
        0.0066,
        -0.60,
        "* p<0.05   ** p<0.01   *** p<0.001 (HAC DM)",
        ha="right",
        va="bottom",
        fontsize=8.0,
        color=OKABE_ITO["slate"],
    )

    # --- Panel B: Single-Group Standalone RPS Ranking (8 Non-Elo pillars vs P_elo & FRQ) ---
    sg_non_elo = sg[sg["group"] != "P_elo"].copy()
    sg_lr = sg_non_elo[sg_non_elo["model_family"] == "LR"].set_index("group")
    sg_gbdt = sg_non_elo[sg_non_elo["model_family"] == "GBDT"].set_index("group")

    sg_order = sg_lr["rps"].sort_values(ascending=True).index.tolist()
    y_sg = np.arange(len(sg_order))[::-1]
    bar_h = 0.34

    elo_lr_rps = float(sg.loc[(sg["group"] == "P_elo") & (sg["model_family"] == "LR"), "rps"].iloc[0])
    frq_rps = float(mc.loc[mc["model_key"] == "FRQ", "rps"].iloc[0])

    ax2.barh(
        y_sg + bar_h / 2,
        [float(sg_lr.loc[g, "rps"]) for g in sg_order],
        height=bar_h,
        color=OKABE_ITO["blue"],
        alpha=0.88,
        edgecolor="white",
        label="Single Pillar (LR)",
        zorder=3,
    )
    ax2.barh(
        y_sg - bar_h / 2,
        [float(sg_gbdt.loc[g, "rps"]) for g in sg_order],
        height=bar_h,
        color=OKABE_ITO["sky"],
        alpha=0.88,
        edgecolor="white",
        label="Single Pillar (GBDT)",
        zorder=3,
    )

    ax2.axvline(
        elo_lr_rps,
        color=OKABE_ITO["vermillion"],
        linestyle="--",
        linewidth=1.5,
        zorder=5,
        label=f"P_elo Benchmark LR ({elo_lr_rps:.4f})",
    )
    ax2.axvline(
        frq_rps,
        color=OKABE_ITO["slate"],
        linestyle=":",
        linewidth=1.5,
        zorder=5,
        label=f"FRQ Baseline ({frq_rps:.4f})",
    )

    for i, g in enumerate(sg_order):
        r_lr = float(sg_lr.loc[g, "rps"])
        r_gb = float(sg_gbdt.loc[g, "rps"])
        ax2.text(
            max(r_lr, r_gb) + 0.0008,
            y_sg[i],
            f"LR {r_lr:.4f} / GB {r_gb:.4f}",
            va="center",
            ha="left",
            fontsize=8.0,
            color=OKABE_ITO["dark"],
            fontweight="bold" if g == "P_xg" else "normal",
        )

    ax2.set_yticks(y_sg)
    ax2.set_yticklabels([GROUP_LABELS[g] for g in sg_order], fontsize=9.2)
    ax2.set_xlim(0.195, 0.255)
    ax2.set_ylim(-0.75, len(sg_order) - 0.35)
    ax2.set_xlabel("Standalone 8-Fold Walk-Forward OOF RPS (Lower = Stronger)")
    ax2.set_title("B. Single-Pillar Standalone Predictive Strength")
    ax2.grid(axis="x", zorder=0)
    ax2.legend(loc="upper right", fontsize=8.1)

    fig.suptitle(
        "Feature-Group Attribution: Expected Goals Leads Alone & In Combination, Backed by Squad Value and PageRank",
        fontsize=12.4,
        fontweight="bold",
        y=1.02,
        color=OKABE_ITO["dark"],
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig2_logo_ablation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_shap_importance(output_dir: Path = OUTPUT_DIR, fig_dir: Path = FIGURES_DIR) -> Path:
    """Figure 3: Two-panel Top-15 features colored by group (MAIN_NO_ELO vs CLEAN_NO_ELO_NO_PR)."""
    fi = pd.read_csv(output_dir / "feature_importance.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 7.0))
    fig.subplots_adjust(wspace=0.46)

    panels = [
        (ax1, "MAIN_NO_ELO_LR", "A. MAIN_NO_ELO (LR, 54 features — with PageRank)"),
        (ax2, "CLEAN_NO_ELO_NO_PR_LR", "B. CLEAN_NO_ELO_NO_PR (LR, 50 features — zero graph ratings)"),
    ]

    groups_present: set[str] = set()
    max_shap = float(
        fi[fi["model_key"].isin(["MAIN_NO_ELO_LR", "CLEAN_NO_ELO_NO_PR_LR"])]
        .groupby("model_key")
        .head(15)["mean_abs_shap"]
        .max()
    )
    x_lim = max_shap * 1.46

    for ax, model_key, title in panels:
        top15 = (
            fi[fi["model_key"] == model_key]
            .sort_values("rank_in_model", ascending=True)
            .head(15)
            .reset_index(drop=True)
        )
        y_pos = np.arange(len(top15))[::-1]
        colors = [GROUP_COLORS.get(str(g), OKABE_ITO["slate"]) for g in top15["feature_group"]]
        groups_present.update(top15["feature_group"].astype(str).tolist())

        ax.barh(
            y_pos,
            top15["mean_abs_shap"],
            height=0.68,
            color=colors,
            alpha=0.90,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )

        for idx, row in top15.iterrows():
            y = y_pos[idx]
            shap_v = float(row["mean_abs_shap"])
            perm_v = float(row["perm_delta_rps"])
            # Annotate exact SHAP and OOF permutation ΔRPS (in 10^-3 units)
            perm_bp = perm_v * 1000.0
            if abs(perm_bp) < 0.005:
                perm_bp = 0.0
            sign_str = "+" if perm_bp > 0 else ""
            ax.text(
                shap_v + max_shap * 0.018,
                y,
                f"{shap_v:.3f}  (perm {sign_str}{perm_bp:.2f}×10⁻³)",
                va="center",
                ha="left",
                fontsize=8.1,
                color=OKABE_ITO["dark"],
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(top15["feature"].tolist(), fontsize=9.0, family="monospace")
        ax.set_xlim(0.0, x_lim)
        ax.set_ylim(-0.65, len(top15) - 0.35)
        ax.set_xlabel("Exact Linear Mean |SHAP| (Log-Odds Contribution)")
        ax.set_title(title, fontsize=10.8)
        ax.grid(axis="x", zorder=0)

    # Shared legend for all 8 Non-Elo feature groups
    ordered_groups = [
        g for g in ("P_xg", "P_tm", "P_pagerank", "P_fans", "P_mgr", "P_weather", "P_rest", "P_travel")
        if g in groups_present
    ]
    handles = [
        mpatches.Patch(color=GROUP_COLORS[g], label=GROUP_LABELS[g]) for g in ordered_groups
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.055),
        frameon=True,
        fontsize=8.9,
        title="Feature Pillar Color Key",
        title_fontsize=9.2,
    )

    fig.suptitle(
        "Top-15 Feature Importances: Exact Linear Mean |SHAP| & OOF Permutation ΔRPS",
        fontsize=13.0,
        fontweight="bold",
        y=0.99,
        color=OKABE_ITO["dark"],
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig3_shap_importance.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_calibration_curves(output_dir: Path = OUTPUT_DIR, fig_dir: Path = FIGURES_DIR) -> Path:
    """Figure 4: 3-class (H, D, A) reliability diagrams with exact Wilson 95% CIs + ECE/Brier."""
    oof = pd.read_parquet(output_dir / "oof_predictions.parquet")
    mc = pd.read_csv(output_dir / "model_comparison.csv").set_index("model_key")

    models_to_plot = [
        ("MAIN_NO_ELO_LR", "Main Non-Elo (LR)", OKABE_ITO["blue"], "o", -0.008),
        ("CLEAN_NO_ELO_NO_PR_LR", "Clean Non-Elo No-PR (LR)", OKABE_ITO["teal"], "^", 0.000),
        ("BENCH_ELO_ONLY_LR", "Goal-Elo Only (LR)", OKABE_ITO["vermillion"], "s", 0.008),
    ]

    ece_cache: dict[str, dict[str, Any]] = {}
    probs_cache: dict[str, np.ndarray] = {}
    for m_key, _, _, _, _ in models_to_plot:
        sub = oof[oof["model_key"] == m_key]
        y = sub["y_true"].to_numpy()
        p = sub[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64)
        ece_cache[m_key] = ece_multiclass(y, p, n_bins=10)
        probs_cache[m_key] = p

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.4), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    class_specs = [
        ("H", 0, "Class H: Home Win"),
        ("D", 1, "Class D: Draw"),
        ("A", 2, "Class A: Away Win"),
    ]

    for ax, (cls_name, cls_idx, cls_title) in zip(axes, class_specs):
        ax.plot([0, 1], [0, 1], linestyle="--", color="#718096", linewidth=1.2, label="Perfect calibration", zorder=1)

        # Subtle prediction density histogram for MAIN_NO_ELO_LR along bottom
        p_main = probs_cache["MAIN_NO_ELO_LR"][:, cls_idx]
        hist_counts, hist_edges = np.histogram(p_main, bins=np.linspace(0, 1, 21))
        hist_norm = (hist_counts / max(hist_counts.max(), 1)) * 0.14
        ax.bar(
            hist_edges[:-1],
            hist_norm,
            width=np.diff(hist_edges),
            align="edge",
            color=OKABE_ITO["light_grey"],
            edgecolor="#CBD5E0",
            linewidth=0.5,
            alpha=0.85,
            zorder=0,
            label="Pred. density (Main LR)" if cls_idx == 0 else None,
        )

        box_lines: list[str] = []
        for m_key, m_label, color, marker, x_off in models_to_plot:
            info = ece_cache[m_key]["per_class"][cls_name]
            counts = np.asarray(info["bin_counts"], dtype=int)
            confs = np.asarray(info["bin_confidences"], dtype=float)
            accs = np.asarray(info["bin_accuracies"], dtype=float)
            w_lo = np.asarray(info["bin_wilson_low"], dtype=float)
            w_hi = np.asarray(info["bin_wilson_high"], dtype=float)

            # Plot bins with >= 10 observations so CIs remain readable
            valid = (counts >= 10) & np.isfinite(confs) & np.isfinite(accs)
            xv = np.clip(confs[valid] + x_off, 0.0, 1.0)
            yv = accs[valid]
            err_lo = np.maximum(0.0, yv - w_lo[valid])
            err_hi = np.maximum(0.0, w_hi[valid] - yv)

            ax.errorbar(
                xv,
                yv,
                yerr=[err_lo, err_hi],
                fmt=f"-{marker}",
                color=color,
                ecolor=color,
                linewidth=1.5,
                elinewidth=1.1,
                capsize=2.8,
                markersize=5.6,
                markeredgecolor="white",
                markeredgewidth=0.7,
                alpha=0.92,
                label=m_label,
                zorder=4,
            )

            short_tag = {"MAIN_NO_ELO_LR": "Main LR", "CLEAN_NO_ELO_NO_PR_LR": "Clean LR", "BENCH_ELO_ONLY_LR": "Elo LR"}[m_key]
            cls_ece = float(info["ece"])
            top_ece = float(mc.loc[m_key, "ece"])
            brier = float(mc.loc[m_key, "brier"])
            box_lines.append(f"{short_tag}: ECE_{cls_name}={cls_ece:.3f} | Brier={brier:.3f}")

        ax.text(
            0.03,
            0.97,
            "\n".join(box_lines),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E0", alpha=0.94),
            zorder=6,
        )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel(f"Predicted Probability P({cls_name})")
        ax.set_title(cls_title)
        ax.grid(True, zorder=0)

    axes[0].set_ylabel("Empirical Outcome Frequency (95% Wilson CI)")

    # Overall top-label ECE caption in bottom-right of Panel C
    summary_ece = (
        f"Top-label ECE (N=3,040):\n"
        f"Main LR: {mc.loc['MAIN_NO_ELO_LR', 'ece']:.4f}  |  "
        f"Clean LR: {mc.loc['CLEAN_NO_ELO_NO_PR_LR', 'ece']:.4f}  |  "
        f"Elo LR: {mc.loc['BENCH_ELO_ONLY_LR', 'ece']:.4f}"
    )
    axes[2].text(
        0.97,
        0.04,
        summary_ece,
        transform=axes[2].transAxes,
        va="bottom",
        ha="right",
        fontsize=7.6,
        color=OKABE_ITO["slate"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7FAFC", edgecolor="#CBD5E0", alpha=0.94),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.05),
        frameon=True,
        fontsize=8.8,
    )

    fig.suptitle(
        "Three-Class Probability Calibration (2018/19–2025/26 OOF, 10-Bin Reliability with 95% Wilson CIs)",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
        color=OKABE_ITO["dark"],
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig4_calibration_curves.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig5_season_stability(output_dir: Path = OUTPUT_DIR, fig_dir: Path = FIGURES_DIR) -> Path:
    """Figure 5: Season-by-season RPS & Accuracy (with COVID 2020/21 shading) + 0d vs 40d horizon degradation."""
    sb = pd.read_csv(output_dir / "season_breakdown.csv")
    hd = pd.read_csv(output_dir / "horizon_diagnostic.csv")

    seasons = sorted(sb["Season"].unique(), key=lambda s: int(str(s).split("/")[0]))
    x_idx = np.arange(len(seasons))
    covid_idx = seasons.index("2020/21")

    fig = plt.figure(figsize=(15.2, 6.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0], wspace=0.30, hspace=0.28)
    ax_rps = fig.add_subplot(gs[0, 0])
    ax_acc = fig.add_subplot(gs[1, 0], sharex=ax_rps)
    ax_hor = fig.add_subplot(gs[:, 1])

    series_specs = [
        ("MAIN_NO_ELO_LR", "Main Non-Elo (LR)", OKABE_ITO["blue"], "o", "-", 2.2),
        ("CLEAN_NO_ELO_NO_PR_LR", "Clean Non-Elo No-PR (LR)", OKABE_ITO["teal"], "^", "--", 1.8),
        ("BENCH_ELO_ONLY_LR", "Goal-Elo Only (LR)", OKABE_ITO["vermillion"], "s", "-.", 2.0),
        ("FRQ", "Empirical Freq. (FRQ)", OKABE_ITO["slate"], "d", ":", 1.5),
    ]

    for m_key, m_label, color, marker, ls, lw in series_specs:
        sub = sb[sb["model_key"] == m_key].set_index("Season").loc[seasons]
        ax_rps.plot(
            x_idx, sub["rps"].to_numpy(), color=color, marker=marker, linestyle=ls,
            linewidth=lw, markersize=6.0, markeredgecolor="white", markeredgewidth=0.6,
            label=m_label, zorder=4,
        )
        ax_acc.plot(
            x_idx, 100.0 * sub["accuracy"].to_numpy(), color=color, marker=marker, linestyle=ls,
            linewidth=lw, markersize=6.0, markeredgecolor="white", markeredgewidth=0.6,
            label=m_label, zorder=4,
        )

    # Shaded COVID 2020/21 band on both left panels
    for ax in (ax_rps, ax_acc):
        ax.axvspan(covid_idx - 0.38, covid_idx + 0.38, color="#FEEBC8", alpha=0.65, zorder=0)
        ax.grid(True, zorder=0)

    ax_rps.text(
        covid_idx,
        0.2545,
        "COVID 2020/21 (Closed Doors)",
        ha="center",
        va="top",
        fontsize=8.1,
        fontweight="bold",
        color="#9C4221",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFAF0", edgecolor="#DD6B20", alpha=0.92),
    )
    ax_rps.set_ylabel("Season OOF RPS (Lower = Better)")
    ax_rps.set_ylim(0.174, 0.258)
    ax_rps.set_title("A. Season-by-Season RPS Stability (2018/19–2025/26)")
    ax_rps.legend(loc="lower center", ncol=2, fontsize=7.9, bbox_to_anchor=(0.50, 0.01))
    plt.setp(ax_rps.get_xticklabels(), visible=False)

    ax_acc.set_ylabel("Season Top-1 Accuracy (%)")
    ax_acc.set_ylim(36.0, 62.5)
    ax_acc.set_xticks(x_idx)
    ax_acc.set_xticklabels(seasons, rotation=28, ha="right")
    ax_acc.set_xlabel("Evaluation Season (380 EPL Matches / Season)")
    ax_acc.set_title("B. Season-by-Season Top-1 Accuracy (%)")

    # --- Right Panel: 0-Day vs 40-Day Horizon Degradation ---
    hd_order = [
        "MAIN_NO_ELO_LR",
        "CLEAN_NO_ELO_NO_PR_LR",
        "MAIN_NO_ELO_GBDT",
        "CLEAN_NO_ELO_NO_PR_GBDT",
        "BENCH_ELO_ONLY_LR",
        "BENCH_ELO_ONLY_GBDT",
    ]
    hd_sub = hd.set_index("model_key").loc[hd_order]
    y_h = np.arange(len(hd_order))[::-1]
    deltas = hd_sub["delta_rps_40d_minus_0d"].to_numpy(dtype=float) * 1000.0  # in 10^-3 RPS
    pvals = hd_sub["dm_p_value_40d_vs_0d"].to_numpy(dtype=float)
    colors_h = [MODEL_COLORS[m] for m in hd_order]

    ax_hor.axvspan(0.0, 2.20, color="#FFF5F5", alpha=0.6, zorder=0)
    ax_hor.axvline(0.0, color=OKABE_ITO["dark"], linestyle="--", linewidth=1.1, zorder=2)

    ax_hor.barh(
        y_h,
        deltas,
        height=0.52,
        color=colors_h,
        alpha=0.88,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    for i, (m_key, d_bp, pv) in enumerate(zip(hd_order, deltas, pvals)):
        y = y_h[i]
        stars = _p_stars(pv)
        r0 = float(hd_sub.loc[m_key, "rps_0d"])
        r40 = float(hd_sub.loc[m_key, "rps_40d"])
        x_label = max(d_bp, 0.0) + 0.06
        txt_top = f"{d_bp:+.2f}×10⁻³ ({_format_p(pv)}{stars})"
        txt_bot = f"0d: {r0:.4f} → 40d: {r40:.4f}"
        ax_hor.text(
            x_label, y + 0.08, txt_top, va="center", ha="left", fontsize=8.3,
            fontweight="bold" if pv < 0.05 else "normal",
            color=OKABE_ITO["vermillion"] if pv < 0.05 else OKABE_ITO["dark"],
        )
        ax_hor.text(
            x_label, y - 0.16, txt_bot, va="center", ha="left", fontsize=7.4,
            color=OKABE_ITO["slate"],
        )

    ax_hor.set_yticks(y_h)
    ax_hor.set_yticklabels([MODEL_SHORT_LABELS[m] for m in hd_order], fontsize=9.0)
    ax_hor.set_xlim(-0.48, 2.25)
    ax_hor.set_ylim(-0.80, len(hd_order) - 0.3)
    ax_hor.set_xlabel("Horizon Degradation ΔRPS = RPS(40d) − RPS(0d)  [×10⁻³]")
    ax_hor.set_title("C. Forecast Horizon Degradation (0-Day vs. 40-Day)")
    ax_hor.grid(axis="x", zorder=0)
    ax_hor.text(
        2.18,
        -0.68,
        "Positive = degrades at 40-day lead →\nGoal-Elo degrades; Non-Elo stays invariant",
        ha="right",
        va="bottom",
        fontsize=8.0,
        style="italic",
        color="#9B2C2C",
    )

    fig.suptitle(
        "Temporal Robustness Across Eight EPL Seasons and Forecast-Lead Degradation",
        fontsize=13.0,
        fontweight="bold",
        y=0.99,
        color=OKABE_ITO["dark"],
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig5_season_stability.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig6_elo_tuning_and_venue_flip(output_dir: Path = OUTPUT_DIR, fig_dir: Path = FIGURES_DIR) -> Path:
    """Figure 6: Pre-2018 Elo k0 x lam RPS heatmap + 30 Jan 2027 Venue-Flip Win Probability shifts."""
    eg = pd.read_csv(output_dir / "elo_tuning_grid.csv")
    best_elo = json.loads((output_dir / "elo_best_params.json").read_text(encoding="utf-8"))
    vf = pd.read_csv(output_dir / "venue_flip_sensitivity.csv")

    opt_k0 = float(best_elo["best_params"]["k0"])
    opt_lam = float(best_elo["best_params"]["lam"])
    opt_ha = float(best_elo["best_params"]["home_adv"])
    opt_rev = float(best_elo["best_params"]["revert_rate"])
    opt_rps = float(best_elo["pre2018_oof_metrics"]["rps"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8, 6.2), gridspec_kw={"width_ratios": [1.0, 1.38]}
    )
    fig.subplots_adjust(wspace=0.58)

    # --- Panel A: Pre-2018 Elo k0 x lam RPS heatmap at optimal (home_adv, revert_rate) ---
    sub_grid = eg[(eg["home_adv"] == opt_ha) & (eg["revert_rate"] == opt_rev)]
    piv = sub_grid.pivot(index="k0", columns="lam", values="rps").sort_index(ascending=True)
    k0_vals = piv.index.to_numpy(dtype=float)
    lam_vals = piv.columns.to_numpy(dtype=float)
    mat = piv.to_numpy(dtype=float)

    im = ax1.imshow(mat, cmap="viridis_r", aspect="auto", origin="lower")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Pre-2018 OOF RPS (Lower = Better)", fontsize=9.0)

    vmin, vmax = float(mat.min()), float(mat.max())
    mid = 0.5 * (vmin + vmax)

    for i, k_val in enumerate(k0_vals):
        for j, l_val in enumerate(lam_vals):
            val = float(mat[i, j])
            is_opt = np.isclose(k_val, opt_k0) and np.isclose(l_val, opt_lam)
            txt_color = "white" if val > mid else "#111827"
            ax1.text(
                j,
                i,
                f"{val:.5f}" + ("\n★ OPT" if is_opt else ""),
                ha="center",
                va="center",
                fontsize=8.6 if is_opt else 8.4,
                fontweight="bold" if is_opt else "normal",
                color="#FFFBEB" if is_opt and val > mid else ("#7C2D12" if is_opt else txt_color),
            )
            if is_opt:
                rect = mpatches.Rectangle(
                    (j - 0.48, i - 0.48), 0.96, 0.96,
                    fill=False, edgecolor="#F59E0B", linewidth=2.6, zorder=5,
                )
                ax1.add_patch(rect)

    ax1.set_xticks(np.arange(len(lam_vals)))
    ax1.set_xticklabels([f"{v:g}" for v in lam_vals])
    ax1.set_yticks(np.arange(len(k0_vals)))
    ax1.set_yticklabels([f"{v:g}" for v in k0_vals])
    ax1.set_xlabel("Goal-Margin Exponent (λ)")
    ax1.set_ylabel("Base Update Rate (k₀)")
    ax1.set_title(
        f"A. Pre-2018 Elo Grid (2014/15–2017/18, N=1,520)\n"
        f"Slice at home_adv={opt_ha:g}, revert={opt_rev:g} | Opt: k₀={opt_k0:g}, λ={opt_lam:g} ({opt_rps:.5f})",
        fontsize=10.2,
    )
    ax1.spines["top"].set_visible(True)
    ax1.spines["right"].set_visible(True)

    # --- Panel B: 30 Jan 2027 Venue-Flip Win Prob Shift for 4 Highlighted Fixtures ---
    # Explicit display order requested in brief
    target_order = [
        ("Liverpool", "Everton"),
        ("Aston Villa", "Ipswich"),
        ("Newcastle", "Brighton"),
        ("Chelsea", "Nott'm Forest"),
    ]
    vf_hi = vf[vf["is_highlighted"] == True].copy()

    y_centers = np.arange(len(target_order))[::-1] * 1.35
    model_offsets = {"non_elo": 0.22, "elo": -0.22}
    model_colors = {"non_elo": OKABE_ITO["blue"], "elo": OKABE_ITO["vermillion"]}
    model_labels = {
        "non_elo": "Main Non-Elo (LR)",
        "elo": "Goal-Elo Only (LR)",
    }

    y_tick_labels: list[str] = []
    legend_added = {"non_elo": False, "elo": False, "off": False, "flp": False}

    for idx, (t_a, t_b) in enumerate(target_order):
        grp = vf_hi[(vf_hi["team_A"] == t_a) & (vf_hi["team_B"] == t_b)]
        row_a = grp[grp["scenario"] == "Scenario_A_Official"].iloc[0]
        row_b = grp[grp["scenario"] == "Scenario_B_Flipped"].iloc[0]

        raw_a = str(row_a["HomeTeam"])
        raw_b = str(row_a["AwayTeam"])
        stad_a = str(row_a["home_stadium"])
        stad_b = str(row_b["home_stadium"])
        cap_a = int(row_a["home_capacity"])
        cap_b = int(row_b["home_capacity"])
        short_stadium_map = {
            "Anfield": "Anfield",
            "Hill Dickinson Stadium": "Hill Dick.",
            "Villa Park": "Villa Park",
            "Portman Road": "Portman Rd",
            "St James' Park": "St James'",
            "Amex Stadium": "Amex",
            "Stamford Bridge": "Stamford Br.",
            "City Ground": "City Ground",
        }
        s_a = short_stadium_map.get(stad_a, stad_a[:12])
        s_b = short_stadium_map.get(stad_b, stad_b[:12])
        y_tick_labels.append(
            f"{raw_a} vs.\n{raw_b}\n({s_a} {round(cap_a/1000)}k ↔ {s_b} {round(cap_b/1000)}k)"
        )

        if idx > 0:
            ax2.axhline(y_centers[idx] + 0.675, color="#E2E8F0", linestyle="-", linewidth=0.9, zorder=1)

        for key_prefix in ("non_elo", "elo"):
            y = y_centers[idx] + model_offsets[key_prefix]
            col = model_colors[key_prefix]
            p_off = float(row_a[f"{key_prefix}_p_team_A_win"])
            p_flp = float(row_b[f"{key_prefix}_p_team_A_win"])
            delta_p = float(row_b[f"{key_prefix}_delta_p_team_A_win"])

            # Determine predicted winning team in Scenario A (Team A home) vs Scenario B (Team B home)
            ftr_a = str(row_a[f"{key_prefix}_FTR"])
            ftr_b = str(row_b[f"{key_prefix}_FTR"])
            win_a = t_a if ftr_a == "H" else (t_b if ftr_a == "A" else "Draw")
            win_b = t_b if ftr_b == "H" else (t_a if ftr_b == "A" else "Draw")
            flipped_pick = win_a != win_b

            # Arrow from Official (Team A Home) -> Flipped (Team B Home)
            ax2.annotate(
                "",
                xy=(p_flp, y),
                xytext=(p_off, y),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.55,head_width=0.28",
                    color=col,
                    lw=2.1,
                    shrinkA=4,
                    shrinkB=4,
                ),
                zorder=3,
            )
            # Points: solid circle = Official (Team A Home), hollow square = Flipped (Team B Home)
            ax2.scatter(
                [p_off], [y], color=col, marker="o", s=62, edgecolor="white", linewidth=0.9, zorder=5,
                label=model_labels[key_prefix] if not legend_added[key_prefix] else None,
            )
            legend_added[key_prefix] = True
            ax2.scatter(
                [p_flp], [y], facecolor="white", edgecolor=col, marker="s", s=56, linewidth=1.8, zorder=5,
            )

            # Text annotation to the right of p_off
            flip_badge = "  [PICK FLIP!]" if flipped_pick else ""
            ax2.text(
                p_off + 0.015,
                y,
                f"{100*delta_p:+.1f}pp{flip_badge}",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold",
                color="#B91C1C" if flipped_pick else col,
            )

    ax2.set_yticks(y_centers)
    ax2.set_yticklabels(y_tick_labels, fontsize=8.5)
    ax2.set_xlim(0.12, 0.94)
    ax2.set_ylim(-0.65, y_centers[0] + 0.72)
    ax2.set_xlabel("Predicted P(Team A Win)  [● Official: Team A Home  →  □ Flipped: Team B Home]")
    ax2.set_title(
        "B. 30 Jan 2027 Venue-Flip Sensitivity (4 Highlighted Fixtures)\n"
        "Shift in Team A Win Probability When Home Advantage Reverses",
        fontsize=10.2,
    )
    ax2.grid(axis="x", zorder=0)

    # Custom clean legend combining models and marker meanings
    leg_handles = [
        plt.Line2D([0], [0], color=OKABE_ITO["blue"], lw=2.2, marker="o", markersize=6.5, label="Main Non-Elo (LR)"),
        plt.Line2D([0], [0], color=OKABE_ITO["vermillion"], lw=2.2, marker="o", markersize=6.5, label="Goal-Elo Only (LR)"),
        plt.Line2D([0], [0], color="#4A5568", lw=0, marker="o", markersize=6.5, label="● Official (Team A Home)"),
        plt.Line2D([0], [0], color="#4A5568", lw=0, marker="s", markerfacecolor="white", markeredgewidth=1.6, markersize=6.5, label="□ Flipped (Team B Home)"),
    ]
    ax2.legend(handles=leg_handles, loc="lower right", fontsize=8.0, ncol=1, frameon=True)

    fig.suptitle(
        "Benchmark Calibration (Pre-2018 Elo Grid) and Counterfactual Venue-Flip Sensitivity (30 Jan 2027)",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
        color=OKABE_ITO["dark"],
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig6_elo_tuning_and_venue_flip.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(output_dir: Path = OUTPUT_DIR, fig_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate all 6 publication-grade 300 DPI PNGs and return their paths."""
    _configure_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_fig1_model_comparison(output_dir=output_dir, fig_dir=fig_dir),
        plot_fig2_logo_ablation(output_dir=output_dir, fig_dir=fig_dir),
        plot_fig3_shap_importance(output_dir=output_dir, fig_dir=fig_dir),
        plot_fig4_calibration_curves(output_dir=output_dir, fig_dir=fig_dir),
        plot_fig5_season_stability(output_dir=output_dir, fig_dir=fig_dir),
        plot_fig6_elo_tuning_and_venue_flip(output_dir=output_dir, fig_dir=fig_dir),
    ]
    return paths


if __name__ == "__main__":
    generated = generate_all_figures()
    for p in generated:
        size_kb = p.stat().st_size / 1024.0
        print(f"Generated {p.name}: {size_kb:.1f} KB")
