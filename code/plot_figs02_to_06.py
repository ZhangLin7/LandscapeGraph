"""Plot Figures 2-6 from equal-area EPSG:6933 result tables and spatial layers."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon
import numpy as np
import pandas as pd
from scipy import stats
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from figure_style import COLORS, clean_axis, export_figure  # noqa: E402

ORIG_DATA = ROOT / "data"
UNI_RES = ROOT / "results"
CACHE_EQ = ROOT / "cache_eq6933"
OUT_FIG = ROOT / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4


def a4_figure(width_mm: float, height_mm: float):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.6,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.4,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.9,
        "axes.linewidth": 0.7,
        "axes.edgecolor": COLORS["ink"],
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "text.color": COLORS["ink"],
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def plabel(ax, letter: str, x=-0.16, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold",
            va="bottom", ha="left", color=COLORS["ink"], clip_on=False)


def draw_north_arrow(ax, x: float = 0.91, y: float = 0.87, h: float = 0.09) -> None:
    """Draw a sleek publication-grade cartographic North arrow in axes coords."""
    w = h * 0.34
    # Left half filled, right half white (classic GIScience compass arrow)
    left_tri = Polygon([[x, y + h], [x - w, y], [x, y + h * 0.25]],
                       closed=True, transform=ax.transAxes,
                       facecolor=COLORS["ink"], edgecolor=COLORS["ink"], lw=0.6, zorder=10)
    right_tri = Polygon([[x, y + h], [x + w, y], [x, y + h * 0.25]],
                        closed=True, transform=ax.transAxes,
                        facecolor="white", edgecolor=COLORS["ink"], lw=0.6, zorder=10)
    ax.add_patch(left_tri)
    ax.add_patch(right_tri)
    ax.text(x, y + h + 0.015, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=COLORS["ink"], zorder=11)


# ---------------------------------------------------------------------------
# Figure 2: Study system, representative URTZ, and multi-sensor validation
# ---------------------------------------------------------------------------
def build_fig02() -> None:
    att = pd.read_csv(ORIG_DATA / "inputs" / "Study_units_405_attributes.csv")
    eq = pd.read_csv(UNI_RES / "equal_area_urtz_summary.csv")
    win = pd.read_csv(UNI_RES / "eq6933_windows_6_9_12km_summary.csv")

    urtz = gpd.read_file(ORIG_DATA / "spatial" / "URTZ_mapping_boundaries_405.gpkg").to_crs("EPSG:6933")
    urban = gpd.read_file(ORIG_DATA / "spatial" / "Urban_mapping_boundaries_valid_405.gpkg").to_crs("EPSG:6933")
    prov = gpd.read_file(ORIG_DATA / "spatial" / "Yunnan_province_boundary.shp").to_crs("EPSG:6933")
    china = gpd.read_file(ORIG_DATA / "spatial" / "China_provincial_boundaries.shp").to_crs("EPSG:6933")
    urtz["Patch_ID"] = urtz["Patch_ID"].astype(int)
    urban["Patch_ID"] = urban["Patch_ID"].astype(int)

    dlst_ann = att["dLST_day"].dropna()
    dlst_sum = att["dLST_day_summer"].dropna()
    det_sum = att["dET_summer"].dropna()
    w_km = att["Mean_TZ_Width"] / 1000.0
    rho_sc, _ = stats.spearmanr(att["Avg_Slope"], att["CVdir"])

    fig = a4_figure(180, 156)
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.42, left=0.06, right=0.98, top=0.95, bottom=0.08)

    # (a) Yunnan 405 URTZs colored by mean slope + North arrow + labeled China inset + Slope colorbar
    ax = fig.add_subplot(gs[0, 0])
    um = urtz.merge(att[["Patch_ID", "Avg_Slope"]], on="Patch_ID", how="left")
    prov.plot(ax=ax, facecolor="#F3F5F4", edgecolor=COLORS["ink"], lw=0.65, zorder=1)
    um.plot(ax=ax, column="Avg_Slope", cmap="YlGnBu", vmin=8, vmax=26, edgecolor=COLORS["ink"], lw=0.14, zorder=2)
    b = prov.total_bounds
    w_b, h_b = b[2] - b[0], b[3] - b[1]
    ax.set_xlim(b[0] - 0.05 * w_b, b[2] + 0.16 * w_b)
    ax.set_ylim(b[1] - 0.24 * h_b, b[3] + 0.06 * h_b)
    ax.set_aspect("equal")
    ax.set_axis_off()
    draw_north_arrow(ax, x=0.90, y=0.82, h=0.095)
    # Scalebar 200 km on bottom-left
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    sx0 = x0 + 0.03 * (x1 - x0)
    sy = y0 + 0.20 * (y1 - y0)
    ax.plot([sx0, sx0 + 200_000], [sy, sy], color=COLORS["ink"], lw=1.6)
    ax.text(sx0 + 100_000, sy + 0.025 * (y1 - y0), "200 km", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    # Clean horizontal slope colorbar at very bottom-left
    sm = plt.cm.ScalarMappable(cmap="YlGnBu", norm=plt.Normalize(vmin=8, vmax=26))
    cax = ax.inset_axes([0.02, 0.03, 0.50, 0.045])
    cb_a = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb_a.set_label("Slope (°)", fontsize=7.8, labelpad=1.5)
    cb_a.set_ticks([8, 17, 26])
    cb_a.ax.tick_params(labelsize=7.4, length=2)
    # Non-overlapping China inset strictly in bottom-right empty corner with label
    ins = ax.inset_axes([0.60, 0.00, 0.40, 0.32])
    china.plot(ax=ins, facecolor="#ECEEEB", edgecolor="#8F9895", lw=0.3)
    prov.plot(ax=ins, facecolor=COLORS["L4"], edgecolor=COLORS["ink"], lw=0.45)
    ins.text(0.06, 0.90, "China", transform=ins.transAxes, ha="left", va="top",
             fontsize=6.9, fontweight="bold", color=COLORS["muted"])
    ins.text(0.50, 0.07, "Yunnan", transform=ins.transAxes, ha="left", va="bottom",
             fontsize=6.7, fontweight="bold", color=COLORS["L4"])
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_edgecolor("#BFC7C4"); sp.set_linewidth(0.6)
    plabel(ax, "a", x=-0.06, y=1.02)

    # (b) Representative mountainous URTZ #113 with centered 60 radial transects + land-cover legend
    ax = fig.add_subplot(gs[0, 1])
    rep_id = 113
    z = np.load(CACHE_EQ / f"urtz_{rep_id}_eq6933.npz")
    arr = z["raster"]
    ox, oy, px = float(z["origin_x"][0]), float(z["origin_y"][0]), float(z["pixel_size"][0])
    h_r, w_r = arr.shape
    ext = (ox, ox + w_r * px, oy - h_r * px, oy)
    lc_cmap = ListedColormap(["#FFFFFF", COLORS["L1"], COLORS["L2"], COLORS["L3"], COLORS["L4"], COLORS["L5"], "#4E5452"])
    ax.imshow(arr, cmap=lc_cmap, vmin=0, vmax=6, extent=ext, interpolation="nearest", zorder=1)
    u_p = urtz[urtz["Patch_ID"] == rep_id].geometry.iloc[0]
    b_p = urban[urban["Patch_ID"] == rep_id].geometry.iloc[0]
    gpd.GeoSeries([u_p]).boundary.plot(ax=ax, color=COLORS["ink"], lw=1.0, zorder=4)
    gpd.GeoSeries([b_p]).plot(ax=ax, facecolor="white", edgecolor=COLORS["ink"], lw=0.8, hatch="///", zorder=5)
    # Cast 60 radial transects from visual centroid of largest urban polygon
    if b_p.geom_type == "MultiPolygon":
        main_b = max(b_p.geoms, key=lambda g: g.area)
        ctr = main_b.centroid if main_b.contains(main_b.centroid) else main_b.representative_point()
    else:
        ctr = b_p.centroid if b_p.contains(b_p.centroid) else b_p.representative_point()
    for deg in range(0, 360, 6):
        rad = np.deg2rad(deg)
        ray = LineString([(ctr.x, ctr.y), (ctr.x + 25000 * np.cos(rad), ctr.y + 25000 * np.sin(rad))])
        seg = ray.intersection(u_p).difference(b_p)
        if seg.is_empty:
            continue
        geoms = [seg] if seg.geom_type == "LineString" else list(getattr(seg, "geoms", []))
        for g in geoms:
            if g.geom_type == "LineString":
                xs_l, ys_l = g.xy
                ax.plot(xs_l, ys_l, color="white", lw=0.55, alpha=0.82, zorder=3)
    w_b, h_b = ext[1] - ext[0], ext[3] - ext[2]
    pad_xb = 0.28 * w_b
    bx0, bx1 = ext[0] - pad_xb, ext[1] + pad_xb
    by0, by1 = ext[2] - 0.04 * h_b, ext[3] + 0.02 * h_b
    ax.set_xlim(bx0, bx1); ax.set_ylim(by0, by1)
    ax.set_aspect("equal"); ax.set_axis_off()
    # Scale bar 3 km strictly in bottom-left whitespace outside polygon
    sx_b = bx0 + 0.02 * (bx1 - bx0)
    sy_b = by0 + 0.04 * (by1 - by0)
    ax.plot([sx_b, sx_b + 3000], [sy_b, sy_b], color=COLORS["ink"], lw=1.6, zorder=8)
    ax.text(sx_b + 1500, sy_b + 0.022 * (by1 - by0), "3 km",
            ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=COLORS["ink"], zorder=9)
    ax.text(0.50, -0.01, "Example URTZ #113 (60 transects)", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.8, fontweight="bold", color=COLORS["ink"])
    # Compact self-contained land-cover legend directly underneath panel (b)
    lc_h2 = [
        Patch(facecolor=COLORS["L1"], label="L1 Forest"),
        Patch(facecolor=COLORS["L2"], label="L2 Shrub"),
        Patch(facecolor=COLORS["L4"], label="L4 Crop"),
        Patch(facecolor="white", edgecolor=COLORS["ink"], hatch="///", label="Urban"),
    ]
    ax.legend(handles=lc_h2, loc="upper center", bbox_to_anchor=(0.50, -0.085),
              ncol=2, fontsize=7.2, frameon=False, handlelength=1.1, handletextpad=0.35, columnspacing=0.9)
    plabel(ax, "b", x=-0.10, y=1.02)

    # (c) MOD11A2 daytime LST contrast
    ax = fig.add_subplot(gs[0, 2])
    bins_t = np.linspace(-4.8, 1.6, 28)
    ax.hist(dlst_ann, bins=bins_t, color=COLORS["L3"], alpha=0.65, edgecolor="white", lw=0.4, label="Annual")
    ax.hist(dlst_sum, bins=bins_t, color=COLORS["substitution"], alpha=0.55, edgecolor="white", lw=0.4, label="Summer")
    ax.axvline(0.0, color=COLORS["ink"], lw=1.0, ls="--", zorder=3)
    ax.axvline(dlst_sum.median(), ymax=0.71, color=COLORS["substitution"], lw=1.45, zorder=4)
    ax.set_xlim(-4.9, 1.9)
    ax.set_ylim(0, 74)
    ax.text(0.03, 0.97, f"Ann: {dlst_ann.median():.2f} K (97.5%)\nSum: {dlst_sum.median():.2f} K (96.8%)\n" + r"$p < 10^{-66}$",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.6, color=COLORS["ink"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=1.0), zorder=6)
    ax.set_xlabel("MOD11A2 ΔLST (K)")
    ax.set_ylabel("Number of URTZs")
    clean_axis(ax, grid_axis="y")
    ax.legend(loc="upper right", bbox_to_anchor=(1.02, 0.72), fontsize=7.6, handlelength=1.0, borderpad=0.2)
    plabel(ax, "c", x=-0.22, y=1.02)

    # (d) Independent MOD16A2 summer ET contrast
    ax = fig.add_subplot(gs[1, 0])
    bins_et = np.linspace(-80, 25, 28)
    ax.hist(np.clip(det_sum, -80, 25), bins=bins_et, color=COLORS["L2"], alpha=0.84, edgecolor="white", lw=0.4)
    ax.axvline(0.0, color=COLORS["ink"], lw=1.0, ls="--", zorder=3)
    ax.axvline(det_sum.median(), ymax=0.72, color=COLORS["L1"], lw=1.45, zorder=4)
    ax.set_ylim(0, 62)
    ax.text(0.03, 0.97, f"MOD16A2 (n = {len(det_sum)})\nmed = {det_sum.median():.1f} mm\n90.0% < 0  " + r"($p < 10^{-56}$)",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.7, color=COLORS["ink"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=1.0), zorder=6)
    ax.set_xlabel("MOD16A2 summer ΔET (mm)")
    ax.set_ylabel("Number of URTZs")
    clean_axis(ax, grid_axis="y")
    plabel(ax, "d", x=-0.22, y=1.02)

    # (e) Terrain slope vs. directional anisotropy (CVdir)
    ax = fig.add_subplot(gs[1, 1])
    sc = ax.scatter(att["Avg_Slope"], att["CVdir"], c=w_km, cmap="viridis_r",
                    vmin=3.0, vmax=6.5, s=15, alpha=0.84, edgecolor="white", lw=0.25, zorder=3)
    # Subtle white pad behind inset colorbar so it never collides with scatter points
    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.44, 0.25, transform=ax.transAxes,
                                boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor="white", edgecolor="none", alpha=0.92, zorder=4))
    cax_e = ax.inset_axes([0.045, 0.11, 0.37, 0.055], zorder=5)
    cb = fig.colorbar(sc, cax=cax_e, orientation="horizontal")
    cb.set_label("Width (km)", fontsize=7.5, labelpad=2.0)
    cb.ax.xaxis.set_label_position("top")
    cb.set_ticks([3, 4.5, 6.5])
    cb.ax.tick_params(labelsize=7.1, length=2, pad=1.5)
    ax.text(0.97, 0.96, f"ρ = {rho_sc:.3f}\n" + r"$p < 10^{-109}$",
            transform=ax.transAxes, va="top", ha="right", fontsize=8.0, color=COLORS["ink"])
    ax.set_xlabel("Mean terrain slope (°)")
    ax.set_ylabel(r"Anisotropy ($\mathrm{CV}_{\mathrm{dir}}$)")
    clean_axis(ax, grid_axis="both")
    plabel(ax, "e", x=-0.22, y=1.02)

    # (f) Adaptive URTZ vs. fixed equal-area buffers
    ax = fig.add_subplot(gs[1, 2])
    lbls = ["Adapt.\n3.2 km", "6 km", "9 km", "12 km"]
    lifts = [eq["lift_L2_L4"].median() * 100.0] + win["lift_median_pct"].tolist()
    agrees = ["base", f"{win.loc[0,'top_contributor_agreement_pct']:.0f}%",
              f"{win.loc[1,'top_contributor_agreement_pct']:.0f}%",
              f"{win.loc[2,'top_contributor_agreement_pct']:.0f}%"]
    xp = np.arange(4)
    ax.bar(xp, lifts, width=0.56, color=[COLORS["L2"], COLORS["L3"], COLORS["L3"], COLORS["L3"]],
           alpha=0.88, edgecolor="white", lw=0.5)
    ax.axhline(10.0, color=COLORS["muted"], lw=0.9, ls=":")
    ax.text(3.38, 10.35, "10% cutoff", ha="right", va="bottom", fontsize=7.6, color=COLORS["muted"])
    ax.text(0.03, 0.77, "(%): top-class agreement\nwith adaptive URTZ",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0, color=COLORS["muted"])
    for xi, lv, ag in zip(xp, lifts, agrees):
        ax.text(xi, lv + 0.35, f"{lv:.2f}%\n({ag})", ha="center", va="bottom", fontsize=7.5, color=COLORS["ink"])
    ax.set_xticks(xp, lbls)
    ax.set_ylim(0, 12.2)
    ax.set_ylabel("Median lift (%)")
    ax.set_xlabel("Equal-area window")
    clean_axis(ax, grid_axis="y")
    plabel(ax, "f", x=-0.22, y=1.02)

    export_figure(fig, OUT_FIG / "Fig02_study_system_and_rs_validation")
    plt.close(fig)
    print("Saved Fig02")


# ---------------------------------------------------------------------------
# FIG 3: Dodged Observed vs 499-Null + 24-Def Stability + Unclipped 10 m Grain
# ---------------------------------------------------------------------------
def build_fig03() -> None:
    eq = pd.read_csv(UNI_RES / "equal_area_urtz_summary.csv")
    null_c = pd.read_csv(UNI_RES / "eq6933_null_contributions.csv")
    nc_pc = null_c[null_c["metric"] == "CorePC"].set_index("group")
    defs = pd.read_csv(UNI_RES / "eq6933_24defs_per_urtz.csv")
    grain = pd.read_csv(UNI_RES / "grain_10m_vs_30m_paired_40urtz.csv")

    fig = a4_figure(180, 152)
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.26, left=0.14, right=0.98, top=0.95, bottom=0.09)

    order_lvls = ["L5", "L3", "L4", "L2"]
    order_lbls = ["Sparse/bare\n(L5)", "Water\n(L3)", "Cropland\n(L4)", "Shrub–grass\n(L2)"]
    y_pos = np.arange(len(order_lvls))

    # (a) Observed vs. 499-replicate null Shapley contributions
    ax = fig.add_subplot(gs[0, 0])
    for yi, lvl in zip(y_pos, order_lvls):
        r = nc_pc.loc[lvl]
        obs = r["obs_group_median"]
        nlo, nhi, nmed = r["null_95_lo"], r["null_95_hi"], r["null_group_median"]
        eff = eq[f"phi_area_ratio_{lvl}"].median()
        c = COLORS[lvl]
        # Null 95% interval bar + hollow square slightly BELOW center
        ax.plot([nlo, nhi], [yi - 0.14, yi - 0.14], color="#8E9B97", lw=4.5, solid_capstyle="round", alpha=0.75, zorder=2,
                label="499-null 95% interval" if yi == 3 else None)
        ax.scatter([nmed], [yi - 0.14], s=34, marker="s", facecolor="white", edgecolor="#3E4946", lw=1.1, zorder=3,
                   label="Null median" if yi == 3 else None)
        # Dodge observed value slightly above null interval
        ax.scatter([obs], [yi + 0.14], s=56, marker="o", facecolor=c, edgecolor="white", lw=0.85, zorder=4,
                   label="Observed (group med.)" if yi == 3 else None)
        if lvl in ("L2", "L4"):
            # Place efficiency and q-value labels to the left of L2 and L4
            ax.text(min(obs, nlo) * 0.68, yi, f"eff = {eff:.2f}, q = {r['q_fdr']:.2f}",
                    va="center", ha="right", fontsize=7.6, color=c, fontweight="bold")
        else:
            ax.text(max(obs, nhi) * 1.45, yi, f"eff = {eff:.2f}",
                    va="center", ha="left", fontsize=7.6, color=c, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(2.2e-4, 0.48)
    ax.set_ylim(-0.55, 3.55)
    ax.set_yticks(y_pos, order_lbls)
    ax.set_xlabel("CorePC Shapley contribution (log scale)")
    clean_axis(ax, grid_axis="x")
    ax.legend(loc="lower right", fontsize=7.4, handletextpad=0.35)
    plabel(ax, "a", x=-0.28, y=1.04)

    # (b) Stability across 24 graph definitions (EPSG:6933)
    ax = fig.add_subplot(gs[0, 1])
    rng = np.random.default_rng(20261126)
    for yi, lvl in zip(y_pos, order_lvls):
        med_by_def = defs.groupby("setting")[f"phi_pc_{lvl}"].median()
        base_val = med_by_def["queen_a1000_c1"]
        jit = rng.uniform(-0.14, 0.14, size=len(med_by_def))
        ax.scatter(med_by_def.to_numpy(), yi + jit, s=22, color=COLORS[lvl], alpha=0.55, edgecolor="none", zorder=2)
        ax.scatter([base_val], [yi], s=50, marker="D", color=COLORS["ink"], edgecolor="white", lw=0.6, zorder=4,
                   label="Baseline definition" if yi == 3 else None)
    ax.set_xscale("log")
    ax.set_xlim(2.2e-4, 0.48)
    ax.set_ylim(-0.55, 3.55)
    ax.set_yticks(y_pos, ["", "", "", ""])
    ax.set_xlabel("Median Shapley across 24 definitions (log)")
    ax.legend(loc="lower right", fontsize=7.6, handletextpad=0.3)
    ax.text(0.97, 0.22, "24 definitions: ρ = 0.934–0.993\ntop-class agreement = 91.9–99.5%",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=7.8, color=COLORS["ink"])
    clean_axis(ax, grid_axis="x")
    plabel(ax, "b", x=-0.08, y=1.04)

    # (c) Native 10 m vs 30 m Shapley concordance (n = 40)
    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(grain["phi_L2"], grain["phi_L2_10m"], s=32, color=COLORS["L2"], alpha=0.86,
               edgecolor="white", lw=0.45, label="L2 Shrub–grass")
    ax.scatter(grain["phi_L4"], grain["phi_L4_10m"], s=32, color=COLORS["L4"], alpha=0.86,
               edgecolor="white", lw=0.45, marker="^", label="L4 Cropland")
    lim = 0.94
    ax.plot([0, lim], [0, lim], color=COLORS["muted"], lw=0.9, ls="--")
    r_l2 = stats.spearmanr(grain["phi_L2"], grain["phi_L2_10m"]).statistic
    r_l4 = stats.spearmanr(grain["phi_L4"], grain["phi_L4_10m"]).statistic
    top_ag = (grain["top_shapley_group"] == grain["top_shapley_10m"]).mean() * 100.0
    ax.text(0.03, 0.97, f"L2 ρ = {r_l2:.3f}, L4 ρ = {r_l4:.3f}\nTop-class agreement = {top_ag:.0f}% (n = 40)",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.5, color=COLORS["ink"])
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("30 m Shapley contribution")
    ax.set_ylabel("Native 10 m Shapley")
    clean_axis(ax, grid_axis="both")
    ax.legend(loc="lower right", fontsize=7.9)
    plabel(ax, "c", x=-0.22, y=1.04)

    # (d) Paired duplicate share and lift (30 m vs. 10 m)
    ax = fig.add_subplot(gs[1, 1])
    sub_d = grain[["dup_share_L2_L4", "dup_share_L2_L4_10m"]].dropna() * 100.0
    sub_l = grain[["lift_L2_L4", "lift_L2_L4_10m"]].dropna() * 100.0
    for x30, x10 in zip(sub_d["dup_share_L2_L4"], sub_d["dup_share_L2_L4_10m"]):
        ax.plot([0, 1], [x30, x10], color="#CFD8D5", lw=0.75, zorder=1)
    ax.scatter(np.zeros(len(sub_d)), sub_d["dup_share_L2_L4"], s=26, color=COLORS["muted"], edgecolor="white", lw=0.4, zorder=3)
    ax.scatter(np.ones(len(sub_d)), sub_d["dup_share_L2_L4_10m"], s=26, color=COLORS["substitution"], edgecolor="white", lw=0.4, zorder=3)
    m30, m10 = sub_d["dup_share_L2_L4"].median(), sub_d["dup_share_L2_L4_10m"].median()
    ax.hlines([m30], -0.22, 0.22, colors=COLORS["ink"], lw=2.3, zorder=4)
    ax.hlines([m10], 0.78, 1.22, colors=COLORS["ink"], lw=2.3, zorder=4)
    # Place median labels above 100%
    ax.text(0, 105.5, f"med {m30:.1f}%\nlift {sub_l['lift_L2_L4'].median():.1f}%",
            ha="center", va="bottom", fontsize=7.9, color=COLORS["ink"], fontweight="bold")
    ax.text(1, 105.5, f"med {m10:.1f}%\nlift {sub_l['lift_L2_L4_10m'].median():.1f}%",
            ha="center", va="bottom", fontsize=7.9, color=COLORS["substitution"], fontweight="bold")
    ax.set_xticks([0, 1], ["30 m\n(EPSG:6933)", "Native 10 m\n(EPSG:6933)"])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(-0.48, 1.48)
    ax.set_ylim(-3, 123)
    ax.set_ylabel(r"Duplicate share $D/(D+E)$ (%)")
    clean_axis(ax, grid_axis="y")
    plabel(ax, "d", x=-0.22, y=1.04)

    export_figure(fig, OUT_FIG / "Fig03_attribution_and_grain_robustness")
    plt.close(fig)
    print("Saved Fig03")


# ---------------------------------------------------------------------------
# FIG 4: Lift ECDF + Observed vs Null D/E + Cross-referenced Typology & Lift Maps
# ---------------------------------------------------------------------------
def build_fig04() -> None:
    eq = pd.read_csv(UNI_RES / "equal_area_urtz_summary.csv")
    typ = pd.read_csv(UNI_RES / "eq6933_order_free_typology.csv")
    de = pd.read_csv(UNI_RES / "eq6933_null_DE_decomposition.csv")

    urtz = gpd.read_file(ORIG_DATA / "spatial" / "URTZ_mapping_boundaries_405.gpkg").to_crs("EPSG:6933")
    prov = gpd.read_file(ORIG_DATA / "spatial" / "Yunnan_province_boundary.shp").to_crs("EPSG:6933")
    urtz["Patch_ID"] = urtz["Patch_ID"].astype(int)
    mapd = urtz.merge(typ[["Patch_ID", "order_free_typology", "lift_L2_L4"]], on="Patch_ID", how="left")

    fig = a4_figure(180, 172)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.88, 1.38], hspace=0.34, wspace=0.28,
                          left=0.10, right=0.97, top=0.95, bottom=0.11)

    # (a) ECDF of symmetric lift (EPSG:6933) with transparent right-tail note
    ax = fig.add_subplot(gs[0, 0])
    lift = np.sort(eq["lift_L2_L4"].dropna().to_numpy()) * 100.0
    y = np.arange(1, len(lift) + 1) / len(lift) * 100.0
    ax.step(lift, y, where="post", color=COLORS["substitution"], lw=1.9)
    med_l = float(np.median(lift))
    ax.axvline(med_l, color=COLORS["ink"], lw=1.0, ls="--")
    ax.axvline(10.0, color=COLORS["muted"], lw=0.9, ls=":")
    ax.axvline(25.0, color=COLORS["emergent"], lw=0.9, ls=":")
    ax.annotate(f"med {med_l:.2f}%", xy=(med_l, 22), xytext=(11.6, 15),
                fontsize=8.0, color=COLORS["ink"], fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="->", color=COLORS["ink"], lw=0.9))
    ax.text(11.2, 46, "10%\n(74.6% <10%)", fontsize=7.8, color=COLORS["muted"])
    ax.text(26.0, 62, "25%\n(9.4% ≥25%)", fontsize=7.8, color=COLORS["emergent"])
    ax.text(45.2, 87, "top 5% >46%\n(max 236%)", ha="right", va="top", fontsize=7.2, color=COLORS["muted"], style="italic")
    ax.set_xlim(0, 46); ax.set_ylim(0, 103)
    ax.set_xlabel("Symmetric lift over better single group (%)")
    ax.set_ylabel("Cumulative URTZs (%)")
    clean_axis(ax, grid_axis="y")
    plabel(ax, "a", x=-0.18, y=1.04)

    # (b) Observed vs. matched-null D and E
    ax = fig.add_subplot(gs[0, 1])
    focal = de[de["pair"].isin(["L2+L4", "L2+L5"])].sort_values("pair").reset_index(drop=True)
    xp = np.arange(2)
    w = 0.34
    ax.bar(xp - w / 2, focal["D_group_median"], w, color=COLORS["substitution"], edgecolor="white", lw=0.5, label="Observed D")
    ax.bar(xp + w / 2, focal["E_group_median"], w, color=COLORS["emergent"], edgecolor="white", lw=0.5, label="Observed E")
    null_d_ref = focal["D_group_median"] - focal["D_excess_eff"]
    null_e_ref = focal["E_group_median"] + focal["E_deficit_eff"]
    ax.scatter(xp - w / 2, null_d_ref, s=44, marker="D", facecolor="white", edgecolor=COLORS["ink"], lw=1.1, zorder=5, label="499-null expectation")
    ax.scatter(xp + w / 2, null_e_ref, s=44, marker="D", facecolor="white", edgecolor=COLORS["ink"], lw=1.1, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(1.5e-5, 2.2)
    for xi, row in enumerate(focal.itertuples(index=False)):
        ax.text(xi - w / 2, max(row.D_group_median, float(null_d_ref.iloc[xi])) * 1.55,
                f"{row.dup_share_group_pct:.1f}%",
                ha="center", va="bottom", fontsize=8.1, color=COLORS["substitution"], fontweight="bold")
        ax.text(xi + w / 2, max(row.E_group_median, float(null_e_ref.iloc[xi])) * 1.60,
                f"{row.E_group_median:.1e}", ha="center", va="bottom", fontsize=7.6, color=COLORS["emergent"])
    ax.set_title("L2+L4 vs null: D +1.21 pp, E −0.07 pp (q = 0.003)",
                 fontsize=7.6, pad=5, color=COLORS["ink"], fontweight="bold")
    ax.set_xticks(xp, ["L2 + L4\n(24/24 neg.)", "L2 + L5\n(15/24 neg.)"])
    ax.set_ylabel("Reconnection mass (log)")
    clean_axis(ax, grid_axis="y")
    ax.legend(loc="upper right", fontsize=7.4, handletextpad=0.35)
    plabel(ax, "b", x=-0.20, y=1.04)

    # (c) Order-free 5-class typology map + North arrow + Fig. 5 case-study pins (#113, #257, #43)
    ax = fig.add_subplot(gs[1, 0])
    prov.plot(ax=ax, facecolor="#F5F7F6", edgecolor=COLORS["muted"], lw=0.65, zorder=1)
    typ_palette = {
        "Redundant substitution (lift <10%)": ("#B64F4A", "Redundant (218; 53.8%)"),
        "Core-intact / maintenance": ("#8D9894", "Core-intact (113; 27.9%)"),
        "Partial complementarity (10-25%)": ("#D18B43", "Partial comp. (37; 9.1%)"),
        "Complementary L2+L4 (lift >=25%)": ("#1B5FA7", "Complementary (25; 6.2%)"),
        "Water-critical (riparian)": ("#238A82", "Riparian L3 (12; 3.0%)"),
    }
    for key, (col, _) in typ_palette.items():
        sub = mapd[mapd["order_free_typology"] == key]
        if len(sub):
            sub.plot(ax=ax, facecolor=col, edgecolor=col, lw=0.7, zorder=2)
    b = prov.total_bounds
    dx, dy = (b[2] - b[0]) * 0.04, (b[3] - b[1]) * 0.04
    ax.set_xlim(b[0] - dx, b[2] + dx); ax.set_ylim(b[1] - dy, b[3] + dy)
    ax.set_aspect("equal"); ax.set_axis_off()
    draw_north_arrow(ax, x=0.91, y=0.84, h=0.085)

    # Highlight Figure 5 case-study URTZs (#113, #257, #43)
    pin_spec = {
        113: ((105_000, -115_000), "#B64F4A"),
        257: ((-155_000, 100_000), "#1B5FA7"),
        43: ((115_000, 90_000), "#238A82"),
    }
    for pid, ((ox_p, oy_p), pcol) in pin_spec.items():
        sub_p = urtz[urtz["Patch_ID"] == pid]
        sub_p.plot(ax=ax, facecolor=pcol, edgecolor=COLORS["ink"], lw=0.85, zorder=6)
        pt = sub_p.geometry.iloc[0].representative_point()
        ax.scatter([pt.x], [pt.y], s=26, facecolor="white", edgecolor=pcol, lw=1.3, zorder=8)
        ax.scatter([pt.x], [pt.y], s=7, facecolor=pcol, zorder=9)
        ax.annotate(f"#{pid}", xy=(pt.x, pt.y), xytext=(pt.x + ox_p, pt.y + oy_p),
                    fontsize=7.6, fontweight="bold", color=pcol, ha="center", va="center",
                    bbox=dict(facecolor="white", edgecolor=pcol, lw=0.85, boxstyle="round,pad=0.22"),
                    arrowprops=dict(arrowstyle="-", color=COLORS["ink"], lw=0.85), zorder=10)

    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    sx0, sy = x0 + 0.04 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([sx0, sx0 + 150_000], [sy, sy], color=COLORS["ink"], lw=1.6)
    ax.text(sx0 + 75_000, sy + 0.02 * (y1 - y0), "150 km", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    handles = [Patch(facecolor=col, edgecolor="none", label=lbl) for col, lbl in typ_palette.values()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, -0.02),
              ncol=2, fontsize=7.6, frameon=False, handletextpad=0.35, columnspacing=0.8)
    plabel(ax, "c", x=-0.04, y=1.01)

    # (d) Symmetric lift map with horizontal colorbar
    ax = fig.add_subplot(gs[1, 1])
    prov.plot(ax=ax, facecolor="#F5F7F6", edgecolor=COLORS["muted"], lw=0.65, zorder=1)
    mapd["lift_pct_clip"] = np.clip(mapd["lift_L2_L4"] * 100.0, 0, 25.0)
    mapd.plot(ax=ax, column="lift_pct_clip", cmap="YlOrBr", vmin=0, vmax=25.0,
              edgecolor="#665544", lw=0.28, zorder=2)
    ax.set_xlim(b[0] - dx, b[2] + dx); ax.set_ylim(b[1] - dy, b[3] + dy)
    ax.set_aspect("equal"); ax.set_axis_off()
    ax.plot([sx0, sx0 + 150_000], [sy, sy], color=COLORS["ink"], lw=1.6)
    ax.text(sx0 + 75_000, sy + 0.02 * (y1 - y0), "150 km", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    sm_d = plt.cm.ScalarMappable(cmap="YlOrBr", norm=plt.Normalize(vmin=0, vmax=25.0))
    cax_d = ax.inset_axes([0.12, -0.10, 0.76, 0.045])
    cb_d = fig.colorbar(sm_d, cax=cax_d, orientation="horizontal")
    cb_d.set_label("Symmetric lift (%, capped at 25%)", fontsize=8.0, labelpad=3.0)
    cb_d.set_ticks([0, 5, 10, 15, 20, 25])
    cb_d.ax.tick_params(labelsize=7.7)
    plabel(ax, "d", x=-0.04, y=1.01)

    export_figure(fig, OUT_FIG / "Fig04_DE_decomposition_and_typology")
    plt.close(fig)
    print("Saved Fig04")


# ---------------------------------------------------------------------------
# FIG 5: Real-Map Spatial Anatomy (#113, #257, #43) — Strictly Aligned & Distinct Cyan L3
# ---------------------------------------------------------------------------
def build_fig05() -> None:
    eq = pd.read_csv(UNI_RES / "equal_area_urtz_summary.csv").set_index("Patch_ID")
    urtz_gdf = gpd.read_file(ORIG_DATA / "spatial" / "URTZ_mapping_boundaries_405.gpkg").to_crs("EPSG:6933")
    urban_gdf = gpd.read_file(ORIG_DATA / "spatial" / "Urban_mapping_boundaries_valid_405.gpkg").to_crs("EPSG:6933")
    urtz_gdf["Patch_ID"] = urtz_gdf["Patch_ID"].astype(int)
    urban_gdf["Patch_ID"] = urban_gdf["Patch_ID"].astype(int)

    sys.path.insert(0, str(ROOT / "code"))
    spec = importlib.util.spec_from_file_location("m3", ROOT / "code" / "03_case_study_corridors.py")
    m3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m3)

    lc_cmap = ListedColormap(["#FFFFFF", COLORS["L1"], COLORS["L2"], COLORS["L3"], COLORS["L4"], COLORS["L5"], "#4E5452"])
    bg_cmap = ListedColormap(["#FFFFFF", "#204A3A", "#CBE7E4", "#9BC8EB", "#F2DEC3", "#ECEAF0", "#D8DCDC"])
    # Palette for routed corridor classes
    link_styles = {
        "D": ("#C0392B", "-"),
        "E": ("#1B5FA7", "-"),
        "L2_only": ("#157A72", "--"),
        "L4_only": ("#C77924", "--"),
        "L3_only": ("#0099CC", "-"),
    }
    cases = [
        (113, "Substitution hotspot\n(URTZ #113: D >> E)", "L2_L4"),
        (257, "Joint-emergent synergy\n(URTZ #257: E >> D)", "L2_L4"),
        (43, "Riparian corridor\n(URTZ #43: L3-critical)", "L3"),
    ]

    fig = a4_figure(180, 158)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.08, wspace=0.06,
                          left=0.015, right=0.985, top=0.91, bottom=0.19)

    # Uniform box aspect ratio across all three columns
    TARGET_ASPECT = 1.24

    for col_idx, (pid, title, mode) in enumerate(cases):
        row_stat = eq.loc[pid]
        arr, ox, oy, px, extent = m3.load_case_data(pid)
        u_poly = urtz_gdf[urtz_gdf["Patch_ID"] == pid]
        b_poly = urban_gdf[urban_gdf["Patch_ID"] == pid]

        # Pad axes symmetrically to match target aspect ratio
        x0_e, x1_e, y0_e, y1_e = extent
        w_e, h_e = x1_e - x0_e, y1_e - y0_e
        cur_asp = h_e / w_e
        if cur_asp < TARGET_ASPECT:
            new_h = w_e * TARGET_ASPECT
            pad_y = 0.5 * (new_h - h_e)
            vx0, vx1, vy0, vy1 = x0_e, x1_e, y0_e - pad_y, y1_e + pad_y
        else:
            new_w = h_e / TARGET_ASPECT
            pad_x = 0.5 * (new_w - w_e)
            vx0, vx1, vy0, vy1 = x0_e - pad_x, x1_e + pad_x, y0_e, y1_e
        vw, vh = vx1 - vx0, vy1 - vy0
        # Reserve clean bottom margin below lowest polygon extent so 3 km scalebar never touches map
        vy0_pad = vy0 - 0.11 * vh
        vh_pad = vy1 - vy0_pad

        l1_c, areas, comp_l1, _ = m3.core_components_on_raster(arr, {1})
        _, _, comp_l2, mask_l2 = m3.core_components_on_raster(arr, {1, 2})
        _, _, comp_l4, mask_l4 = m3.core_components_on_raster(arr, {1, 4})
        _, _, comp_l24, mask_l24 = m3.core_components_on_raster(arr, {1, 2, 4})
        _, _, comp_l3, mask_l3 = m3.core_components_on_raster(arr, {1, 3})
        routed = m3.extract_routed_backbone(
            l1_c, areas, comp_l1, comp_l2, comp_l4, comp_l24, comp_l3,
            mask_l2, mask_l4, mask_l24, mask_l3, ox, oy, px, mode, top_n=16
        )
        # Show only L3_only corridors in riparian panel (f)
        if mode == "L3":
            routed = [item for item in routed if item[0] == "L3_only"]

        # Top row
        ax_t = fig.add_subplot(gs[0, col_idx])
        ax_t.imshow(arr, cmap=lc_cmap, vmin=0, vmax=6, extent=extent, interpolation="nearest", zorder=1)
        u_poly.boundary.plot(ax=ax_t, color=COLORS["ink"], lw=0.9, zorder=3)
        if len(b_poly):
            b_poly.plot(ax=ax_t, facecolor="white", edgecolor=COLORS["ink"], lw=0.7, hatch="///", alpha=0.92, zorder=4)
        ax_t.set_xlim(vx0, vx1); ax_t.set_ylim(vy0_pad, vy1)
        ax_t.set_aspect("equal"); ax_t.set_axis_off()
        ax_t.set_title(title, fontsize=9.1, fontweight="bold", pad=5, color=COLORS["ink"])
        # Uniform bottom-left scalebar 3 km strictly in pure whitespace below polygon
        sx0 = vx0 + 0.04 * vw
        sy = vy0_pad + 0.015 * vh_pad
        ax_t.plot([sx0, sx0 + 3000], [sy, sy], color=COLORS["ink"], lw=1.8, zorder=10)
        ax_t.text(sx0 + 1500, sy + 0.020 * vh_pad, "3 km", ha="center", va="bottom",
                  fontsize=8.0, fontweight="bold", color=COLORS["ink"], zorder=11)
        plabel(ax_t, chr(ord("a") + col_idx), x=0.02, y=0.92)

        # Bottom row
        ax_b = fig.add_subplot(gs[1, col_idx])
        ax_b.imshow(arr, cmap=bg_cmap, vmin=0, vmax=6, extent=extent, interpolation="nearest", zorder=1)
        u_poly.boundary.plot(ax=ax_b, color=COLORS["muted"], lw=0.75, zorder=2)
        if len(b_poly):
            b_poly.plot(ax=ax_b, facecolor="white", edgecolor=COLORS["muted"], lw=0.55, zorder=3)
        for ltype, mass, xs, ys in sorted(routed, key=lambda x: x[1]):
            color, ls = link_styles[ltype]
            lw = float(np.clip(1.2 + 3.2 * np.sqrt(mass), 1.3, 3.4))
            ax_b.plot(xs, ys, color="white", lw=lw + 1.5, ls="-", alpha=0.92, solid_capstyle="round", zorder=5)
            ax_b.plot(xs, ys, color=color, lw=lw, ls=ls, alpha=0.96, solid_capstyle="round", zorder=6)
            ax_b.scatter([xs[0], xs[-1]], [ys[0], ys[-1]], s=14, facecolor=color, edgecolor="white", lw=0.5, zorder=7)
        ax_b.set_xlim(vx0, vx1); ax_b.set_ylim(vy0_pad, vy1)
        ax_b.set_aspect("equal"); ax_b.set_axis_off()
        plabel(ax_b, chr(ord("d") + col_idx), x=0.02, y=0.92)

        if mode == "L2_L4":
            badge = (
                f"CorePC: {row_stat['CorePC_L1']:.2f} → {row_stat['CorePC_L1_L2_L3_L4']:.2f}\n"
                f"D = {row_stat['D_empty_L2_L4']:.3f} | E = {row_stat['E_empty_L2_L4']:.3f}\n"
                f"Lift = +{row_stat['lift_L2_L4']*100:.1f}%"
            )
        else:
            badge = (
                f"CorePC: {row_stat['CorePC_L1']:.2f} → {row_stat['CorePC_L1']+row_stat['gain_L3']:.2f} (+L3)\n"
                f"L3 +{row_stat['gain_L3']:.2f} vs L2 +{row_stat['gain_L2']:.3f}\n"
                f"Water share = {row_stat['pct_L3']*100:.1f}%"
            )
        ax_b.text(0.50, -0.02, badge, transform=ax_b.transAxes, ha="center", va="top",
                  fontsize=7.9, color=COLORS["ink"],
                  bbox=dict(facecolor="#F7F8F7", edgecolor=COLORS["grid"], lw=0.6, boxstyle="round,pad=0.35"))

    lc_h = [
        Patch(facecolor=COLORS["L1"], label="L1 Core"),
        Patch(facecolor=COLORS["L2"], label="L2 Shrub–grass"),
        Patch(facecolor=COLORS["L4"], label="L4 Cropland"),
        Patch(facecolor=COLORS["L3"], label="L3 Water"),
        Patch(facecolor=COLORS["L5"], label="L5 Sparse"),
        Patch(facecolor="white", edgecolor=COLORS["ink"], hatch="///", label="Urban"),
    ]
    lk_h = [
        Line2D([0], [0], color="#C0392B", lw=2.2, ls="-", label="Duplicate D"),
        Line2D([0], [0], color="#1B5FA7", lw=2.2, ls="-", label="Emergent E"),
        Line2D([0], [0], color="#157A72", lw=1.8, ls="--", label="L2-only"),
        Line2D([0], [0], color="#C77924", lw=1.8, ls="--", label="L4-only"),
        Line2D([0], [0], color="#0099CC", lw=2.2, ls="-", label="Water L3"),
    ]
    fig.legend(handles=lc_h, loc="lower center", bbox_to_anchor=(0.5, 0.048),
               ncol=6, fontsize=7.9, frameon=False, handletextpad=0.35, columnspacing=0.9)
    fig.legend(handles=lk_h, loc="lower center", bbox_to_anchor=(0.5, 0.010),
               ncol=5, fontsize=7.9, frameon=False, handletextpad=0.35, columnspacing=1.0)

    export_figure(fig, OUT_FIG / "Fig05_spatial_anatomy_D_vs_E")
    plt.close(fig)
    print("Saved Fig05")


# ---------------------------------------------------------------------------
# FIG 6: Continuous Resistance Transitions (Consistent Shading + Grouped Legend)
# ---------------------------------------------------------------------------
def build_fig06() -> None:
    summary = pd.read_csv(UNI_RES / "resistance_sensitivity_summary.csv")
    RHO_LIST = (1.0, 2.0, 5.0, 10.0, 20.0)
    D50_LIST = (250.0, 500.0, 1000.0, 2000.0, 5000.0, np.inf)
    d50_labels = {250.0: "250 m", 500.0: "500 m", 1000.0: "1 km", 2000.0: "2 km", 5000.0: "5 km", np.inf: "∞ (focal bin.)"}
    d50_colors = {250.0: "#B64F4A", 500.0: "#D18B43", 1000.0: "#238A82", 2000.0: "#4F7FA7", 5000.0: "#6B5B95", np.inf: "#1D2925"}
    x_pos = np.arange(len(RHO_LIST))
    x_ticks = [f"{int(r)}×" for r in RHO_LIST]
    xlabel_rho = r"Cropland-to-shrub resistance ratio ($\rho = r_{\mathrm{L4}} / r_{\mathrm{L2}}$)"

    fig = a4_figure(180, 152)
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.32, left=0.11, right=0.98, top=0.94, bottom=0.09)

    # (a) Duplicate share + consistent asymmetric regime shading (rho >= 5x)
    ax = fig.add_subplot(gs[0, 0])
    ax.axvspan(1.6, 4.35, color="#F6F1EE", alpha=0.72, zorder=0)
    for d50 in D50_LIST:
        sub = summary[summary["D50_m"] == d50].sort_values("rho")
        y = sub["dup_share_urtz_median"].to_numpy() * 100.0
        ax.plot(x_pos, y, marker="s" if np.isinf(d50) else "o", ms=4.8, lw=1.7,
                ls="--" if np.isinf(d50) else "-", color=d50_colors[d50], label=d50_labels[d50])
    ax.set_xlim(-0.25, 4.25)
    ax.set_xticks(x_pos, x_ticks)
    ax.set_xlabel(xlabel_rho)
    ax.set_ylabel(r"Duplicate share $D/(D+E)$ (%)")
    ax.set_ylim(83, 101.5)
    clean_axis(ax, grid_axis="y")
    ax.legend(title=r"Dispersal scale $D_{50}$", title_fontsize=7.9, fontsize=7.5, loc="lower left", ncol=2, columnspacing=0.65)
    plabel(ax, "a", x=-0.20, y=1.04)

    # (b) Symmetric lift + consistent asymmetric regime shading
    ax = fig.add_subplot(gs[0, 1])
    ax.axvspan(1.6, 4.35, color="#F6F1EE", alpha=0.72, zorder=0)
    for d50 in D50_LIST:
        sub = summary[summary["D50_m"] == d50].sort_values("rho")
        y = sub["lift_urtz_median"].to_numpy() * 100.0
        ax.plot(x_pos, y, marker="s" if np.isinf(d50) else "o", ms=4.8, lw=1.7,
                ls="--" if np.isinf(d50) else "-", color=d50_colors[d50])
    ax.axhline(10.0, color=COLORS["muted"], lw=1.0, ls=":")
    ax.text(4.05, 10.35, "10% threshold", ha="right", va="bottom", fontsize=7.9, color=COLORS["muted"])
    ax.set_xlim(-0.25, 4.25)
    ax.set_xticks(x_pos, x_ticks)
    ax.set_xlabel(xlabel_rho)
    ax.set_ylabel("Median symmetric lift (%)")
    ax.set_ylim(-0.4, 11.4)
    clean_axis(ax, grid_axis="y")
    plabel(ax, "b", x=-0.20, y=1.04)

    # (c) Asymmetric substitution scissors — cleanly grouped 2-column legend (Col 1 = L2 on L4, Col 2 = L4 on L2)
    ax = fig.add_subplot(gs[1, 0])
    ax.axvspan(1.6, 4.35, color="#F6F1EE", alpha=0.72, zorder=0)
    scales_c = ((500.0, "--"), (1000.0, "-"), (2000.0, ":"))
    # Plot ALL 3 teal L2-on-L4 curves first -> Column 1 of legend
    for d50, ls in scales_c:
        sub = summary[summary["D50_m"] == d50].sort_values("rho")
        ax.plot(x_pos, sub["add_L2_given_L4_median"].to_numpy() * 100.0, marker="o", ms=4.5, lw=1.7, ls=ls,
                color=COLORS["L2"], label=f"L2 on L4 ({d50_labels[d50]})")
    # Plot ALL 3 orange L4-on-L2 curves second -> Column 2 of legend
    for d50, ls in scales_c:
        sub = summary[summary["D50_m"] == d50].sort_values("rho")
        ax.plot(x_pos, sub["add_L4_given_L2_median"].to_numpy() * 100.0, marker="^", ms=4.5, lw=1.7, ls=ls,
                color=COLORS["L4"], label=f"L4 on L2 ({d50_labels[d50]})")
    ax.set_yscale("log")
    ax.set_ylim(0.25, 6500)
    ax.set_xlim(-0.25, 4.25)
    ax.set_xticks(x_pos, x_ticks)
    ax.set_xlabel(xlabel_rho)
    ax.set_ylabel("Conditional gain (%, log)")
    clean_axis(ax, grid_axis="y")
    ax.legend(fontsize=7.2, loc="upper left", ncol=2, columnspacing=0.6, handlelength=1.55)
    ax.annotate("Adding shrub–grass\nto cropland", xy=(3.0, 165), xytext=(2.55, 11.5),
                fontsize=7.6, color=COLORS["L2"], fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=COLORS["L2"], lw=1.0))
    ax.annotate("Adding cropland\nto shrub–grass", xy=(3.0, 1.8), xytext=(0.15, 0.42),
                fontsize=7.6, color=COLORS["L4"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COLORS["L4"], lw=1.0))
    plabel(ax, "c", x=-0.20, y=1.04)

    # (d) Share where L2 > L4 + shaded asymmetric zone
    ax = fig.add_subplot(gs[1, 1])
    ax.axvspan(1.6, 4.35, color="#F6F1EE", alpha=0.72, zorder=0)
    for d50 in D50_LIST:
        sub = summary[summary["D50_m"] == d50].sort_values("rho")
        y = sub["L2_stronger_share"].to_numpy() * 100.0
        ax.plot(x_pos, y, marker="s" if np.isinf(d50) else "o", ms=4.8, lw=1.7,
                ls="--" if np.isinf(d50) else "-", color=d50_colors[d50])
    ax.axhline(50.0, color=COLORS["muted"], lw=0.9, ls=":")
    ax.text(3.0, 54.5, "Asymmetric\nsubstitution (ρ ≥ 5×)", ha="center", va="bottom",
            fontsize=7.8, color=COLORS["substitution"], fontweight="bold")
    ax.set_xlim(-0.25, 4.25)
    ax.set_xticks(x_pos, x_ticks)
    ax.set_xlabel(xlabel_rho)
    ax.set_ylabel("URTZs where L2 > L4 (%)")
    ax.set_ylim(45, 102)
    clean_axis(ax, grid_axis="y")
    plabel(ax, "d", x=-0.20, y=1.04)

    export_figure(fig, OUT_FIG / "Fig06_resistance_transitions")
    plt.close(fig)
    print("Saved Fig06")


def main() -> None:
    build_fig02()
    build_fig03()
    build_fig04()
    build_fig05()
    build_fig06()


if __name__ == "__main__":
    main()
