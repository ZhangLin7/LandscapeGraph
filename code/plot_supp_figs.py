"""Plot Supplementary Figures S1 and S2 from EPSG:6933 summary tables."""
from __future__ import annotations

from pathlib import Path
import sys

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from figure_style import COLORS, clean_axis  # noqa: E402

ORIG_DATA = ROOT / "data"
UNI_RES = ROOT / "results"
OUT_SUP = ROOT / "figures"
OUT_SUP.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def draw_north_arrow(ax, x=0.91, y=0.83, h=0.09) -> None:
    w = h * 0.34
    ax.add_patch(Polygon([[x, y + h], [x - w, y], [x, y + h * 0.25]],
                         closed=True, transform=ax.transAxes,
                         facecolor=COLORS["ink"], edgecolor=COLORS["ink"], lw=0.6, zorder=10))
    ax.add_patch(Polygon([[x, y + h], [x + w, y], [x, y + h * 0.25]],
                         closed=True, transform=ax.transAxes,
                         facecolor="white", edgecolor=COLORS["ink"], lw=0.6, zorder=10))
    ax.text(x, y + h + 0.015, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=COLORS["ink"], zorder=11)


def build_fig_s1() -> Path:
    setup_style()
    att = pd.read_csv(ORIG_DATA / "inputs" / "Study_units_405_attributes.csv")
    eq = pd.read_csv(UNI_RES / "equal_area_urtz_summary.csv")
    win = pd.read_csv(UNI_RES / "eq6933_windows_6_9_12km_summary.csv")
    w_km = att["Mean_TZ_Width"] / 1000.0

    fig = plt.figure(figsize=(172 * MM, 74 * MM))
    gs = fig.add_gridspec(1, 2, wspace=0.34, left=0.08, right=0.98, top=0.90, bottom=0.16)

    # (a) Full observed URTZ width distribution (n = 405)
    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(2.8, 8.6, 26)
    ax.hist(w_km, bins=bins, color=COLORS["L2"], alpha=0.84, edgecolor="white", lw=0.45)
    ax.axvline(3.0, color=COLORS["ink"], lw=1.0, ls="--", zorder=4)
    ax.axvline(w_km.median(), color=COLORS["substitution"], lw=1.4, zorder=4)
    ax.set_xlim(2.6, 12.6)
    ax.axvline(12.0, color=COLORS["muted"], lw=1.0, ls=":", zorder=4)
    ax.text(11.85, 85, "12 km search cap\n(never reached)", ha="right", va="top",
            fontsize=7.6, color=COLORS["muted"])
    ax.text(0.45, 0.94, f"Median = {w_km.median():.2f} km\nIQR = {w_km.quantile(0.25):.2f}–{w_km.quantile(0.75):.2f} km\nMax = {w_km.max():.2f} km (n = 405)\n3.0 km eval. floor",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.7, color=COLORS["ink"],
            bbox=dict(facecolor="white", edgecolor="#D8DFDC", lw=0.5, boxstyle="round,pad=0.3"))
    ax.set_xlabel("Mean radial URTZ width (km)")
    ax.set_ylabel("Number of URTZs")
    clean_axis(ax, grid_axis="y")
    ax.text(-0.15, 1.04, "a", transform=ax.transAxes, fontsize=11.0, fontweight="bold")

    # (b) Pure EPSG:6933 fixed-window comparison (lift + <10% share + top-class agreement)
    ax = fig.add_subplot(gs[0, 1])
    lbls = ["Adapt.\n(3.2 km)", "6 km", "9 km", "12 km"]
    lifts = [eq["lift_L2_L4"].median() * 100.0] + win["lift_median_pct"].tolist()
    lt10 = [(eq["lift_L2_L4"] < 0.10).mean() * 100.0] + win["lift_below_10pct_share"].tolist()
    agrees = ["base"] + [f"{v:.1f}%" for v in win["top_contributor_agreement_pct"]]
    xp = np.arange(4)
    ax.bar(xp, lifts, width=0.54, color=[COLORS["L2"], COLORS["L3"], COLORS["L3"], COLORS["L3"]],
           alpha=0.88, edgecolor="white", lw=0.5)
    ax.axhline(10.0, color=COLORS["muted"], lw=0.9, ls=":")
    ax.text(3.38, 10.25, "10% threshold", ha="right", va="bottom", fontsize=7.5, color=COLORS["muted"])
    for xi, lv, s10, ag in zip(xp, lifts, lt10, agrees):
        ax.text(xi, lv + 0.3, f"{lv:.2f}%\n(<10%: {s10:.0f}%)\n[{ag}]",
                ha="center", va="bottom", fontsize=7.0, color=COLORS["ink"])
    ax.set_xticks(xp, lbls)
    ax.set_ylim(0, 11.6)
    ax.set_ylabel("Median symmetric lift (%)")
    ax.set_xlabel("Equal-area window  ([top-class agreement])")
    clean_axis(ax, grid_axis="y")
    ax.text(-0.15, 1.04, "b", transform=ax.transAxes, fontsize=11.0, fontweight="bold")

    out = OUT_SUP / "FigS1_width_and_window_sensitivity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Built Fig. S1 ->", out)
    return out


def build_fig_s2() -> Path:
    setup_style()
    e12 = pd.read_csv(ORIG_DATA / "results" / "context_portfolios" / "e12_paired_results.csv")
    cp = pd.read_csv(ORIG_DATA / "results" / "context_portfolios" / "TableS_conditional_patch_portfolios.csv")
    urtz = gpd.read_file(ORIG_DATA / "spatial" / "URTZ_mapping_boundaries_405.gpkg").to_crs("EPSG:6933")
    prov = gpd.read_file(ORIG_DATA / "spatial" / "Yunnan_province_boundary.shp").to_crs("EPSG:6933")
    urtz["Patch_ID"] = urtz["Patch_ID"].astype(int)

    sub5 = e12[np.isclose(e12["budget_share"], 0.05)].copy()
    sub5["delta_pp"] = sub5["delta_joint_loss"] * 100.0
    m = urtz.merge(sub5[["Patch_ID", "delta_pp"]], on="Patch_ID", how="left")

    fig = plt.figure(figsize=(172 * MM, 82 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 0.95], wspace=0.26, left=0.03, right=0.97, top=0.91, bottom=0.17)

    # (a) Yunnan spatial pattern of updated-minus-static joint loss at 5% cap
    ax = fig.add_subplot(gs[0, 0])
    prov.plot(ax=ax, facecolor="#F5F7F6", edgecolor=COLORS["muted"], lw=0.65, zorder=1)
    m["delta_clip"] = np.clip(m["delta_pp"], 0.0, 1.0)
    m.plot(ax=ax, column="delta_clip", cmap="YlGnBu", vmin=0.0, vmax=1.0,
           edgecolor="#506060", lw=0.22, zorder=2)
    b = prov.total_bounds
    dx, dy = (b[2] - b[0]) * 0.04, (b[3] - b[1]) * 0.04
    ax.set_xlim(b[0] - dx, b[2] + dx); ax.set_ylim(b[1] - dy, b[3] + dy)
    ax.set_aspect("equal"); ax.set_axis_off()
    draw_north_arrow(ax, x=0.91, y=0.83, h=0.09)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    sx0, sy = x0 + 0.04 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([sx0, sx0 + 150_000], [sy, sy], color=COLORS["ink"], lw=1.5)
    ax.text(sx0 + 75_000, sy + 0.02 * (y1 - y0), "150 km", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    sm = plt.cm.ScalarMappable(cmap="YlGnBu", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    cax = ax.inset_axes([0.10, -0.10, 0.80, 0.05])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Updated − static loss (pp, cap 1.0)", fontsize=7.6, labelpad=2.5)
    cb.ax.tick_params(labelsize=7.3)
    ax.text(-0.02, 1.02, "a", transform=ax.transAxes, fontsize=11.0, fontweight="bold")

    # (b) Paired extra loss across 0.5%-5.0% non-core area caps (with 95% CIs)
    ax = fig.add_subplot(gs[0, 1])
    xp = np.arange(len(cp))
    eff = cp["paired_effect_pp"].to_numpy()
    err_lo = eff - cp["ci_low_pp"].to_numpy()
    err_hi = cp["ci_high_pp"].to_numpy() - eff
    ax.errorbar(xp, eff, yerr=[err_lo, err_hi], fmt="o-", color=COLORS["L2"], ecolor=COLORS["ink"],
                elinewidth=1.1, capsize=3.5, ms=5.5, lw=1.7)
    for xi, ev, bc in zip(xp, eff, cp["better_count"]):
        ax.text(xi, ev + err_hi[xi] + 0.008, f"+{ev:.3f} pp\n({int(bc)}/405)",
                ha="center", va="bottom", fontsize=7.3, color=COLORS["ink"])
    ax.set_xticks(xp, [f"{v:.1f}%" for v in cp["area_budget_percent"]])
    ax.set_xlim(-0.42, 3.42)
    ax.set_ylim(0, max(cp["ci_high_pp"]) * 1.38)
    ax.set_xlabel("Non-core area removal budget cap")
    ax.set_ylabel("Paired extra CorePC loss (pp)")
    clean_axis(ax, grid_axis="y")
    ax.text(-0.16, 1.02, "b", transform=ax.transAxes, fontsize=11.0, fontweight="bold")

    out = OUT_SUP / "FigS2_conditional_vs_static_map.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Built Fig. S2 ->", out)
    return out


if __name__ == "__main__":
    build_fig_s1()
    build_fig_s2()
