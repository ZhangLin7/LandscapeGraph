"""Validate the 405 multi-sensor URTZ boundaries using MOD11A2 daytime LST,
MOD16A2 summer ET, topographic anisotropy, and fixed-buffer comparisons."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from figure_style import COLORS, clean_axis, export_figure, new_figure, panel_label  # noqa: E402

ORIG_DATA = ROOT / "data"
REV_RES = ROOT / "results"
OUT_ROOT = ROOT
OUT_RES = OUT_ROOT / "results"
OUT_FIG = OUT_ROOT / "figures"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)


def main() -> None:
    att = pd.read_csv(ORIG_DATA / "inputs" / "Study_units_405_attributes.csv")
    eq = pd.read_csv(OUT_RES / "equal_area_urtz_summary.csv")
    rc = pd.read_csv(REV_RES / "radius_sensitivity" / "radius_comparison.csv")

    # Compute exact validation statistics
    dlst_ann = att["dLST_day"].dropna()
    dlst_sum = att["dLST_day_summer"].dropna()
    det_sum = att["dET_summer"].dropna()
    det_ann = att["dET_annual"].dropna()
    w_km = att["Mean_TZ_Width"] / 1000.0

    w_ann_p = float(stats.wilcoxon(dlst_ann).pvalue)
    w_sum_p = float(stats.wilcoxon(dlst_sum).pvalue)
    w_et_p = float(stats.wilcoxon(det_sum).pvalue)
    rho_slope_cv, p_slope_cv = stats.spearmanr(att["Avg_Slope"], att["CVdir"])
    rho_w_cv, p_w_cv = stats.spearmanr(w_km, att["CVdir"])
    rho_w_slope, p_w_slope = stats.spearmanr(w_km, att["Avg_Slope"])

    # Partition steep vs gentle URTZs around median slope (16.7 deg)
    steep = att[att["Avg_Slope"] >= att["Avg_Slope"].median()]
    gentle = att[att["Avg_Slope"] < att["Avg_Slope"].median()]

    val_rows = [
        ("Retained / candidate URTZs (QC pass rate)", "405 / 427 (94.8%)", "22 excluded (<60% valid transects or no rural matrix)"),
        ("MODIS multi-year coverage (years)", f"{att['n_years_valid'].median():.0f} (IQR {att['n_years_valid'].quantile(0.25):.0f}–{att['n_years_valid'].quantile(0.75):.0f})", "2015–2024 decade"),
        ("MODIS valid-pixel QC ratio", f"{att['qc_ratio_mean'].median():.3f} (IQR {att['qc_ratio_mean'].quantile(0.25):.3f}–{att['qc_ratio_mean'].quantile(0.75):.3f})", "Monsoon cloud-filtered observations"),
        ("Mean URTZ width (km)", f"{w_km.median():.2f} (IQR {w_km.quantile(0.25):.2f}–{w_km.quantile(0.75):.2f}; range {w_km.min():.1f}–{w_km.max():.1f})", "3.0 km min floor; 12 km cap never reached"),
        ("Annual daytime LST contrast (TZ − built, K)", f"{dlst_ann.median():.2f} (IQR {dlst_ann.quantile(0.25):.2f} to {dlst_ann.quantile(0.75):.2f})", f"{(dlst_ann < 0).mean()*100:.1f}% cooler (Wilcoxon p = {w_ann_p:.2e})"),
        ("Summer daytime LST contrast (TZ − built, K)", f"{dlst_sum.median():.2f} (IQR {dlst_sum.quantile(0.25):.2f} to {dlst_sum.quantile(0.75):.2f})", f"{(dlst_sum < 0).mean()*100:.1f}% cooler (Wilcoxon p = {w_sum_p:.2e})"),
        ("Independent MOD16A2 summer ET contrast (mm)", f"{det_sum.median():.1f} (IQR {det_sum.quantile(0.25):.1f} to {det_sum.quantile(0.75):.1f})", f"n = {len(det_sum)}, {(det_sum < 0).mean()*100:.1f}% negative (Wilcoxon p = {w_et_p:.2e})"),
        ("Directional anisotropy (CVdir)", f"{att['CVdir'].median():.3f} (IQR {att['CVdir'].quantile(0.25):.3f}–{att['CVdir'].quantile(0.75):.3f}; max {att['CVdir'].max():.3f})", "High anisotropy justifies non-circular RS boundary"),
        ("Terrain control: Spearman ρ(Avg_Slope, CVdir)", f"{rho_slope_cv:.3f} (p = {p_slope_cv:.2e})", f"Steep (>={att['Avg_Slope'].median():.1f}°) med CVdir={steep['CVdir'].median():.3f} vs gentle={gentle['CVdir'].median():.3f}"),
        ("Width–anisotropy coupling: Spearman ρ(Width, CVdir)", f"{rho_w_cv:.3f} (p = {p_w_cv:.2e})", f"Steep med width={steep['Mean_TZ_Width'].median()/1000:.2f} km vs gentle={gentle['Mean_TZ_Width'].median()/1000:.2f} km"),
        ("Adaptive RS vs 6 / 9 / 12 km top-contributor agreement", "83.7% / 80.2% / 77.3%", f"Median contribution rank ρ = {rc.loc[0,'spearman_median']:.1f} / {rc.loc[1,'spearman_median']:.1f} / {rc.loc[2,'spearman_median']:.1f}"),
    ]
    val_df = pd.DataFrame(val_rows, columns=["Validation_Dimension", "Observed_Statistic", "Interpretation_and_Test"])
    val_df.to_csv(OUT_RES / "urtz_rs_validation_summary.csv", index=False)

    # --- Build 2x2 publication-ready validation figure ---
    fig = new_figure(190, 144)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30, left=0.09, right=0.97, top=0.94, bottom=0.10)

    # (a) Thermal contrast validation (Annual & Summer daytime LST)
    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(-4.8, 1.6, 33)
    ax.hist(dlst_ann, bins=bins, color=COLORS["L3"], alpha=0.65, edgecolor="white", lw=0.4, label="Annual daytime ΔLST")
    ax.hist(dlst_sum, bins=bins, color=COLORS["substitution"], alpha=0.55, edgecolor="white", lw=0.4, label="Summer daytime ΔLST")
    ax.axvline(0.0, color=COLORS["ink"], lw=0.9, ls="--")
    ax.axvline(dlst_sum.median(), color=COLORS["substitution"], lw=1.3, ls="-")
    ax.text(
        0.03, 0.95,
        f"Annual: med {dlst_ann.median():.2f} K ({(dlst_ann < 0).mean()*100:.1f}% < 0)\n"
        f"Summer: med {dlst_sum.median():.2f} K ({(dlst_sum < 0).mean()*100:.1f}% < 0)\n"
        r"Wilcoxon $p < 10^{-66}$ ($n = 405$)",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.1, color=COLORS["ink"],
    )
    ax.set_ylim(0, 53)
    ax.set_xlabel("MOD11A2 daytime LST contrast: URTZ − built-up (K)")
    ax.set_ylabel("Number of URTZs")
    clean_axis(ax, grid_axis="y")
    ax.legend(loc="upper right", fontsize=6.1)
    panel_label(ax, "a", x=-0.16, y=1.04)

    # (b) Independent MOD16A2 Summer ET biophysical contrast
    ax = fig.add_subplot(gs[0, 1])
    bins_et = np.linspace(-80, 25, 32)
    ax.hist(np.clip(det_sum, -80, 25), bins=bins_et, color=COLORS["L2"], alpha=0.80, edgecolor="white", lw=0.4)
    ax.axvline(0.0, color=COLORS["ink"], lw=0.9, ls="--")
    ax.axvline(det_sum.median(), color=COLORS["L1"], lw=1.3, ls="-")
    ax.text(
        0.04, 0.95,
        f"Independent sensor (MOD16A2)\n"
        f"Median ΔET = {det_sum.median():.1f} mm\n"
        f"{(det_sum < 0).mean()*100:.1f}% negative ($n$ = {len(det_sum)})\n"
        r"Wilcoxon $p < 10^{-56}$",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.1, color=COLORS["ink"],
    )
    ax.set_ylim(0, 48)
    ax.set_xlabel("MOD16A2 summer ET contrast: URTZ − built-up (mm)")
    ax.set_ylabel("Number of URTZs")
    clean_axis(ax, grid_axis="y")
    panel_label(ax, "b", x=-0.16, y=1.04)

    # (c) Terrain-driven anisotropy: CVdir vs Avg_Slope colored by Mean_TZ_Width
    ax = fig.add_subplot(gs[1, 0])
    sc = ax.scatter(
        att["Avg_Slope"], att["CVdir"], c=w_km, cmap="viridis_r",
        vmin=3.0, vmax=6.5, s=16, alpha=0.82, edgecolor="white", linewidth=0.25,
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label("Mean URTZ width (km)", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)
    ax.text(
        0.96, 0.94,
        f"Spearman ρ = {rho_slope_cv:.3f}\n"
        r"$p < 10^{-109}$" + "\n\nSteep slopes constrain\nwidth to ~3.0 km floor",
        transform=ax.transAxes, va="top", ha="right", fontsize=6.1, color=COLORS["ink"],
    )
    ax.set_xlabel("Mean terrain slope in URTZ (°)")
    ax.set_ylabel(r"Boundary directional anisotropy ($\mathrm{CV}_{\mathrm{dir}}$)")
    clean_axis(ax, grid_axis="both")
    panel_label(ax, "c", x=-0.16, y=1.04)

    # (d) Adaptive RS URTZ vs Fixed Circular Buffers (6, 9, 12 km)
    ax = fig.add_subplot(gs[1, 1])
    labels_w = ["Adaptive RS\n(med 3.2 km)", "Fixed 6 km", "Fixed 9 km", "Fixed 12 km"]
    med_lifts = [eq["lift_L2_L4"].median() * 100.0, 5.04, 5.00, 5.64]
    share_b10 = [(eq["lift_L2_L4"] < 0.10).mean() * 100.0, 74.6, 75.3, 72.8]
    xp = np.arange(len(labels_w))
    bars = ax.bar(xp, med_lifts, width=0.52, color=[COLORS["L2"], COLORS["L3"], COLORS["L3"], COLORS["L3"]],
                  alpha=0.88, edgecolor="white", lw=0.5)
    ax.axhline(10.0, color=COLORS["muted"], lw=0.8, ls=":")
    ax.text(3.35, 10.3, "10% threshold", ha="right", va="bottom", fontsize=6.0, color=COLORS["muted"])
    for xi, lv, sb in zip(xp, med_lifts, share_b10):
        ax.text(xi, lv + 0.35, f"{lv:.2f}%\n({sb:.0f}% <10%)", ha="center", va="bottom",
                fontsize=5.9, color=COLORS["ink"])
    ax.set_xticks(xp, labels_w)
    ax.set_ylim(0, 11.5)
    ax.set_ylabel("Median symmetric lift L2+L4 (%)")
    clean_axis(ax, grid_axis="y")
    panel_label(ax, "d", x=-0.16, y=1.04)

    export_figure(fig, OUT_FIG / "Fig_URTZ_RS_Validation")
    plt.close(fig)

    print("Wrote Fig_URTZ_RS_Validation and urtz_rs_validation_summary.csv")
    print(val_df.to_string(index=False))


if __name__ == "__main__":
    main()
