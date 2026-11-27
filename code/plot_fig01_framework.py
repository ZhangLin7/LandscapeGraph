"""Plot Figure 1: overview of multi-sensor graph construction, relation-level
D/E decomposition, and geospatial uncertainty modules."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from figure_style import COLORS, export_figure  # noqa: E402

OUT_FIG = ROOT / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4


def setup_a4_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.4,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def draw_section_header(ax, y_top: float, letter: str, title: str, show_top_rule: bool = False) -> None:
    """Draw section header with panel letter, title, and divider rule."""
    if show_top_rule:
        ax.plot([1.0, 99.0], [y_top + 1.3, y_top + 1.3], color="#CFD6D4", lw=0.75, zorder=2)
    ax.text(1.2, y_top - 1.2, letter, ha="left", va="center",
            fontsize=11.5, fontweight="bold", color=COLORS["ink"], zorder=4)
    ax.text(4.6, y_top - 1.2, title, ha="left", va="center",
            fontsize=9.1, fontweight="bold", color=COLORS["ink"], zorder=4)


def draw_arrow(ax, x0, y0, x1, y1, color="#3A4642", lw=1.25):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=4.8,head_width=2.7",
        color=color, lw=lw, zorder=8
    ))


def iso_poly(cx, cy, w, h, skew, u0=0.0, u1=1.0, v0=0.0, v1=1.0):
    def pt(u, v):
        x = (cx - w / 2 - skew) + u * w + v * (2 * skew)
        y = (cy - h / 2) + v * h
        return [x, y]
    return np.array([pt(u0, v0), pt(u1, v0), pt(u1, v1), pt(u0, v1)])


def draw_eo_stack(ax):
    """Draw 3 isometric textured EO data layers with strict 1-to-1 leader lines."""
    cx, w, h, skew = 9.6, 12.2, 4.1, 2.2
    ys = [84.2, 77.9, 71.6]

    # Bottom layer: ESA WorldCover 2021 micro-mosaic (4x4 isometric grid)
    lc_grid = [
        [COLORS["L1"], COLORS["L1"], COLORS["L2"], COLORS["L4"]],
        [COLORS["L1"], COLORS["L2"], COLORS["L4"], COLORS["L4"]],
        [COLORS["L2"], COLORS["L3"], COLORS["L2"], COLORS["L1"]],
        [COLORS["L4"], COLORS["L3"], COLORS["L1"], COLORS["L1"]],
    ]
    for r in range(4):
        for c in range(4):
            pts = iso_poly(cx, ys[2], w, h, skew, c / 4, (c + 1) / 4, r / 4, (r + 1) / 4)
            ax.add_patch(Polygon(pts, closed=True, facecolor=lc_grid[r][c],
                                 edgecolor="white", lw=0.35, alpha=0.92, zorder=3))
    ax.add_patch(Polygon(iso_poly(cx, ys[2], w, h, skew), closed=True,
                         facecolor="none", edgecolor=COLORS["L1"], lw=0.85, zorder=4))

    # Middle layer: MODIS NDVI/LST/ET continuous thermal-veg gradient
    grad_cols = ["#D97B6C", "#E7A78B", "#EBD8AE", "#BBD9C4", "#7BB59D"]
    for i, gc in enumerate(grad_cols):
        pts = iso_poly(cx, ys[1], w, h, skew, i / 5, (i + 1) / 5, 0.0, 1.0)
        ax.add_patch(Polygon(pts, closed=True, facecolor=gc, edgecolor="none", alpha=0.88, zorder=5))
    ax.add_patch(Polygon(iso_poly(cx, ys[1], w, h, skew), closed=True,
                         facecolor="none", edgecolor="#9B6644", lw=0.85, zorder=6))

    # Top layer: GHS-BUILT-S urban core footprint
    ax.add_patch(Polygon(iso_poly(cx, ys[0], w, h, skew), closed=True,
                         facecolor="#E7EFF3", edgecolor="#4F7FA7", lw=0.85, alpha=0.92, zorder=7))
    core_pts = iso_poly(cx, ys[0], w, h, skew, 0.34, 0.68, 0.28, 0.72)
    ax.add_patch(Polygon(core_pts, closed=True, facecolor="#4B5553",
                         edgecolor=COLORS["ink"], lw=0.6, alpha=0.9, zorder=8))

    # 1-to-1 horizontal leader ticks + aligned labels
    meta = [
        (ys[0], "GHS-BUILT-S (2020)", "Urban cores ≥ 5 km²", "#4F7FA7"),
        (ys[1], "MODIS NDVI, LST, ET", "2015–2024 (250 m–1 km)", "#9B6644"),
        (ys[2], "ESA WorldCover 2021", "10 m and 30 m (EPSG:6933)", COLORS["L1"]),
    ]
    x_right_edge = cx + w / 2 + skew * 0.5
    for y_l, t1, t2, col in meta:
        ax.plot([x_right_edge + 0.5, x_right_edge + 2.2], [y_l, y_l],
                color=col, lw=0.85, zorder=9)
        ax.scatter([x_right_edge + 0.5], [y_l], s=9, color=col, zorder=10)
        ax.text(x_right_edge + 2.7, y_l + 0.9, t1, ha="left", va="center",
                fontsize=8.0, fontweight="bold", color=COLORS["ink"], zorder=9)
        ax.text(x_right_edge + 2.7, y_l - 1.25, t2, ha="left", va="center",
                fontsize=7.3, color=COLORS["muted"], zorder=9)


def draw_curved_edge(ax, p0, p1, offset, col, lw, ls="-", zorder=4, alpha=1.0):
    t = np.linspace(0, 1, 36)
    x0, y0 = p0
    x1, y1 = p1
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = x1 - x0, y1 - y0
    norm = max(np.hypot(dx, dy), 1e-6)
    nx, ny = -dy / norm, dx / norm
    cx_m = mx + offset * nx
    cy_m = my + offset * ny
    bx = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx_m + t ** 2 * x1
    by = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy_m + t ** 2 * y1
    ax.plot(bx, by, color=col, lw=lw, ls=ls, alpha=alpha, solid_capstyle="round", zorder=zorder)


def draw_consistent_coalition_card(ax, cx, cy, title, mode, subtitle):
    """Topologically & geometrically consistent 4-coalition fixed-core landscape."""
    ax.add_patch(Rectangle(
        (cx - 10.1, cy - 10.0), 20.2, 20.0,
        facecolor="white", edgecolor="#D2DAD7", linewidth=0.65, zorder=2
    ))
    ax.text(cx, cy + 8.9, title, ha="center", va="top",
            fontsize=8.1, fontweight="bold", color=COLORS["ink"], zorder=6)

    pos = {
        "A": (cx - 6.3, cy + 2.6),
        "B": (cx + 6.3, cy + 2.6),
        "C": (cx - 6.3, cy - 4.3),
        "D": (cx + 6.3, cy - 4.3),
    }
    p_l2_top = (cx, cy + 4.4)
    p_l4_top = (cx, cy + 0.8)
    p_l2_bot = (cx - 2.0, cy - 4.3)
    p_l4_bot = (cx + 2.0, cy - 4.3)

    l2_on = mode in ("L2", "L24")
    l4_on = mode in ("L4", "L24")
    both = mode == "L24"

    ghost_ec = "#CBD3D0"
    if not l2_on:
        draw_curved_edge(ax, pos["A"], pos["B"], +3.5, "#E1E7E5", 0.85, ls=":", zorder=3)
        ax.plot([pos["C"][0], p_l2_bot[0]], [pos["C"][1], p_l2_bot[1]], color="#E1E7E5", lw=0.85, ls=":", zorder=3)
        for px, py in (p_l2_top, p_l2_bot):
            ax.add_patch(Circle((px, py), 0.95, facecolor="#F7F9F8", edgecolor=ghost_ec, lw=0.65, ls="--", zorder=4))
    if not l4_on:
        draw_curved_edge(ax, pos["A"], pos["B"], -3.5, "#E1E7E5", 0.85, ls=":", zorder=3)
        ax.plot([pos["D"][0], p_l4_bot[0]], [pos["D"][1], p_l4_bot[1]], color="#E1E7E5", lw=0.85, ls=":", zorder=3)
        for px, py in (p_l4_top, p_l4_bot):
            ax.add_patch(Circle((px, py), 0.95, facecolor="#F7F9F8", edgecolor=ghost_ec, lw=0.65, ls="--", zorder=4))
    if not both:
        ax.plot([p_l2_bot[0] + 1.0, p_l4_bot[0] - 1.0], [p_l2_bot[1], p_l4_bot[1]],
                color="#D5DDD9", lw=0.8, ls=":", zorder=3)

    if l2_on:
        col_top = COLORS["substitution"] if both else COLORS["L2"]
        draw_curved_edge(ax, pos["A"], pos["B"], +3.5, col_top, 2.3 if both else 2.0, ls="-", zorder=5)
        col_bot = "#1B5FA7" if both else COLORS["L2"]
        ax.plot([pos["C"][0], p_l2_bot[0]], [pos["C"][1], p_l2_bot[1]],
                color=col_bot, lw=2.2 if both else 1.9, solid_capstyle="round", zorder=5)
        for px, py in (p_l2_top, p_l2_bot):
            ax.add_patch(Circle((px, py), 1.05, facecolor=COLORS["L2"], edgecolor="white", lw=0.8, zorder=7))

    if l4_on:
        col_top = COLORS["substitution"] if both else COLORS["L4"]
        draw_curved_edge(ax, pos["A"], pos["B"], -3.5, col_top, 2.3 if both else 2.0, ls="-", zorder=5)
        col_bot = "#1B5FA7" if both else COLORS["L4"]
        ax.plot([pos["D"][0], p_l4_bot[0]], [pos["D"][1], p_l4_bot[1]],
                color=col_bot, lw=2.2 if both else 1.9, solid_capstyle="round", zorder=5)
        for px, py in (p_l4_top, p_l4_bot):
            ax.add_patch(Circle((px, py), 1.05, facecolor=COLORS["L4"], edgecolor="white", lw=0.8, zorder=7))

    if both:
        ax.plot([p_l2_bot[0], p_l4_bot[0]], [p_l2_bot[1], p_l4_bot[1]],
                color="#1B5FA7", lw=2.6, solid_capstyle="round", zorder=6)
        ax.text(cx, cy + 6.0, "D (parallel)", ha="center", va="center",
                fontsize=7.6, fontweight="bold", color=COLORS["substitution"], zorder=9)
        ax.text(cx, cy - 1.85, "E (serial)", ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="#1B5FA7", zorder=9)
    elif mode == "L2":
        ax.text(cx - 2.0, cy - 2.3, "dead-end", ha="center", va="center",
                fontsize=6.9, color=COLORS["muted"], style="italic", zorder=8)
    elif mode == "L4":
        ax.text(cx + 2.0, cy - 2.3, "dead-end", ha="center", va="center",
                fontsize=6.9, color=COLORS["muted"], style="italic", zorder=8)

    for lbl, (nx, ny) in pos.items():
        ax.add_patch(Circle((nx, ny), 1.65, facecolor=COLORS["L1"], edgecolor="white", lw=0.95, zorder=8))
        ax.text(nx, ny, lbl, ha="center", va="center", fontsize=7.9, fontweight="bold", color="white", zorder=9)

    ax.text(cx, cy - 8.7, subtitle, ha="center", va="center",
            fontsize=7.3, color=COLORS["muted"], zorder=6)


def main() -> None:
    setup_a4_style()
    fig = plt.figure(figsize=(180 * MM, 160 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 95)
    ax.axis("off")

    # =========================================================================
    # PANEL a (TOP): Multi-sensor Earth observation and equal-area graph construction
    # =========================================================================
    draw_section_header(
        ax, 93.4, "a",
        "Multi-sensor Earth observation and equal-area graph construction",
        show_top_rule=False,
    )

    draw_eo_stack(ax)
    draw_arrow(ax, 37.5, 77.9, 40.0, 77.9, "#3A4642", lw=1.25)

    # Middle panel: Adaptive radial URTZ delineation
    ax.add_patch(Rectangle((40.6, 66.8), 29.0, 22.8, facecolor="white", edgecolor="#D2DAD7", lw=0.65, zorder=2))
    ax.text(55.1, 88.5, "Adaptive radial URTZ delineation", ha="center", va="top",
            fontsize=8.2, fontweight="bold", color=COLORS["ink"], zorder=4)

    ucx, ucy = 47.2, 78.2
    thetas = np.linspace(0, 2 * np.pi, 25)[:-1]
    radii = 4.4 + 1.25 * np.sin(2 * thetas + 0.4) + 0.62 * np.cos(3 * thetas - 0.5)
    ux = ucx + radii * np.cos(thetas)
    uy = ucy + radii * 0.96 * np.sin(thetas)
    ax.add_patch(Polygon(np.column_stack([ux, uy]), closed=True,
                         facecolor="#E5F3EF", edgecolor=COLORS["L2"], lw=0.95, zorder=3))
    for i, (tx, ty) in enumerate(zip(ux, uy)):
        if i == 0:
            ax.plot([ucx, tx], [ucy, ty], color=COLORS["substitution"], lw=1.35, zorder=5)
            ax.scatter([tx], [ty], s=18, color=COLORS["substitution"], edgecolor="white", lw=0.5, zorder=6)
        else:
            ax.plot([ucx, tx], [ucy, ty], color=COLORS["L2"], lw=0.4, alpha=0.55, zorder=4)
    ax.add_patch(Circle((ucx, ucy), 1.60, facecolor="white", edgecolor=COLORS["ink"], lw=0.9, hatch="////", zorder=6))

    px0, px1, py0, py1 = 55.8, 68.2, 73.2, 84.2
    xs_s = np.linspace(px0, px1, 40)
    t_s = (xs_s - px0) / (px1 - px0)
    y_lst = py0 + 5.8 + 4.3 * np.exp(-4.0 * t_s)
    y_ndv = py0 + 0.8 + 4.1 * (1 - np.exp(-4.0 * t_s))
    ax.plot([px0, px1], [py0, py0], color=COLORS["ink"], lw=0.7, zorder=4)
    ax.plot([px0, px0], [py0, py1], color=COLORS["ink"], lw=0.7, zorder=4)
    ax.plot(xs_s, y_lst, color=COLORS["substitution"], lw=1.5, zorder=5)
    ax.plot(xs_s, y_ndv, color=COLORS["L1"], lw=1.5, zorder=5)
    r_star_x = px0 + 0.54 * (px1 - px0)
    ax.plot([r_star_x, r_star_x], [py0, py1 - 0.6], color=COLORS["ink"], lw=0.85, ls="--", zorder=4)
    ax.scatter([r_star_x], [py0 + 5.8 + 4.3 * np.exp(-4.0 * 0.54)], s=16, color=COLORS["substitution"],
               edgecolor="white", lw=0.45, zorder=6)
    ax.text(px1, y_lst[-1] + 0.85, "LST", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=COLORS["substitution"], zorder=6)
    ax.text(px1, y_ndv[-1] - 0.55, "NDVI", ha="right", va="top", fontsize=7.4, fontweight="bold", color=COLORS["L1"], zorder=6)
    ax.text(r_star_x + 0.4, py1 - 0.4, "r*", ha="left", va="top", fontsize=7.6, fontweight="bold", color=COLORS["ink"], zorder=6)
    ax.text((px0 + px1) / 2, py0 - 0.7, "Distance r", ha="center", va="top", fontsize=7.1, color=COLORS["ink"], zorder=5)
    ax.text(55.1, 68.4, "60 transects (6°); Theil–Sen, ΔET check",
            ha="center", va="center", fontsize=7.0, color=COLORS["muted"], zorder=5)

    draw_arrow(ax, 70.1, 77.9, 72.5, 77.9, "#3A4642", lw=1.25)

    # Right panel: Raster to graph and cost grid
    ax.add_patch(Rectangle((73.0, 66.8), 25.4, 22.8, facecolor="white", edgecolor="#D2DAD7", lw=0.65, zorder=2))
    ax.text(85.7, 88.5, "Raster to graph and cost grid", ha="center", va="top",
            fontsize=8.0, fontweight="bold", color=COLORS["ink"], zorder=4)

    rx0, ry0, rsz = 75.0, 74.0, 7.6
    rcols = [
        [COLORS["L1"], COLORS["L2"], COLORS["L2"], COLORS["L1"]],
        [COLORS["L1"], COLORS["L4"], COLORS["L4"], COLORS["L1"]],
        [COLORS["L2"], COLORS["L3"], COLORS["L4"], COLORS["L2"]],
        [COLORS["L1"], COLORS["L2"], COLORS["L4"], COLORS["L1"]],
    ]
    for rr in range(4):
        for cc in range(4):
            ax.add_patch(Rectangle((rx0 + cc * (rsz / 4), ry0 + rr * (rsz / 4)),
                                   rsz / 4, rsz / 4, facecolor=rcols[rr][cc],
                                   edgecolor="white", lw=0.45, zorder=4))
    ax.add_patch(Rectangle((rx0, ry0), rsz, rsz, facecolor="none", edgecolor=COLORS["ink"], lw=0.85, zorder=5))
    ax.text(rx0 + rsz / 2, ry0 - 1.1, "EPSG:6933", ha="center", va="top", fontsize=7.2, fontweight="bold", color=COLORS["ink"], zorder=5)

    draw_arrow(ax, 83.4, 77.8, 86.1, 77.8, "#3A4642", lw=1.1)

    gpts = [(88.5, 80.9), (95.1, 80.9), (88.5, 74.9), (95.1, 74.9)]
    gm = (91.8, 77.9)
    for gx, gy in gpts:
        ax.plot([gx, gm[0]], [gy, gm[1]], color="#7F8C88", lw=1.05, zorder=4)
    ax.plot([gpts[0][0], gpts[1][0]], [gpts[0][1], gpts[1][1]], color=COLORS["L2"], lw=1.35, ls="-", zorder=4)
    ax.plot([gpts[2][0], gpts[3][0]], [gpts[2][1], gpts[3][1]], color=COLORS["L4"], lw=1.35, ls="--", zorder=4)
    for gx, gy in gpts:
        ax.add_patch(Circle((gx, gy), 1.25, facecolor=COLORS["L1"], edgecolor="white", lw=0.75, zorder=6))
        ax.text(gx, gy, "L1", ha="center", va="center", fontsize=6.6, fontweight="bold", color="white", zorder=7)
    ax.add_patch(Circle(gm, 1.05, facecolor=COLORS["L4"], edgecolor="white", lw=0.7, zorder=6))
    ax.text(91.8, 72.9, "Queen or Dijkstra", ha="center", va="top", fontsize=7.1, color=COLORS["muted"], zorder=5)
    ax.text(85.7, 68.4, r"Fixed L1 core, $2^4 = 16$ exact coalitions", ha="center", va="center",
            fontsize=7.2, color=COLORS["ink"], zorder=5)

    # =========================================================================
    # PANEL b (MIDDLE): Exact relation-level decomposition (binary and continuous)
    # =========================================================================
    draw_section_header(
        ax, 62.6, "b",
        "Exact relation-level decomposition for binary contiguity and continuous resistance",
        show_top_rule=True,
    )

    draw_consistent_coalition_card(ax, 11.7, 48.8, r"Baseline core ($\emptyset$)", "empty", "L1 fixed; 0 pairs linked")
    draw_consistent_coalition_card(ax, 33.0, 48.8, "Add shrub–grass {L2}", "L2", "A–B linked; C dead-end")
    draw_consistent_coalition_card(ax, 54.3, 48.8, "Add cropland {L4}", "L4", "A–B linked again; D dead-end")
    draw_consistent_coalition_card(ax, 75.6, 48.8, "Joint {L2, L4}: D vs E", "L24", "Red = duplicate D; blue = E")

    # Right panel inside b: Continuous CorePCw decay curve
    ax.add_patch(Rectangle((86.8, 38.8), 11.6, 20.0, facecolor="white", edgecolor="#D2DAD7", lw=0.65, zorder=2))
    ax.text(92.6, 57.7, "Continuous\nCorePCw", ha="center", va="top",
            fontsize=8.0, fontweight="bold", color=COLORS["ink"], zorder=4)
    dx_c = np.linspace(89.2, 97.2, 35)
    tt = (dx_c - 89.2) / 8.0
    ax.plot([89.2, 97.2], [45.2, 45.2], color=COLORS["ink"], lw=0.7, zorder=3)
    ax.plot([89.2, 89.2], [45.2, 52.4], color=COLORS["ink"], lw=0.7, zorder=3)
    ax.plot(dx_c, 45.2 + 6.6 * np.exp(-1.4 * tt), color=COLORS["L2"], lw=1.55, zorder=4)
    ax.plot(dx_c, 45.2 + 6.6 * np.exp(-5.0 * tt), color=COLORS["L4"], lw=1.55, ls="--", zorder=4)
    ax.text(88.7, 51.8, r"$p^*$", ha="right", va="center", fontsize=7.5, color=COLORS["ink"], zorder=5)
    ax.text(93.2, 44.3, r"Cost $d^*$", ha="center", va="top", fontsize=7.2, color=COLORS["ink"], zorder=5)
    ax.text(97.2, 47.3, "L2", ha="right", va="bottom", fontsize=7.2, fontweight="bold", color=COLORS["L2"], zorder=5)
    ax.text(94.8, 45.6, "L4", ha="left", va="bottom", fontsize=7.2, fontweight="bold", color=COLORS["L4"], zorder=5)
    ax.text(92.6, 41.7, r"$p^*=e^{-\alpha d^*}$", ha="center", va="center", fontsize=7.8, color=COLORS["ink"], zorder=5)
    ax.text(92.6, 39.9, r"$\rho=1\text{–}20\times$", ha="center", va="center", fontsize=7.4, fontweight="bold", color=COLORS["L4"], zorder=5)

    # Clean hairline equation band (color-coded blue E & red D)
    ax.add_patch(Rectangle((1.6, 33.9), 96.8, 3.4, facecolor="#F9FAFA", edgecolor="#D2DAD7", lw=0.65, zorder=3))
    y_eq = 35.6
    ax.text(3.2, y_eq, "Exact closure identity:", ha="left", va="center", fontsize=8.1, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(21.2, y_eq, r"$I_{ij} \equiv$", ha="left", va="center", fontsize=8.4, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(25.3, y_eq, r"$E_{ij}$", ha="left", va="center", fontsize=8.4, fontweight="bold", color="#1B5FA7", zorder=5)
    ax.text(28.3, y_eq, r"$-$", ha="left", va="center", fontsize=8.4, fontweight="bold", color=COLORS["ink"], zorder=5)
    ax.text(30.1, y_eq, r"$D_{ij}$", ha="left", va="center", fontsize=8.4, fontweight="bold", color=COLORS["substitution"], zorder=5)
    ax.text(34.3, y_eq, "where", ha="left", va="center", fontsize=7.9, color=COLORS["muted"], zorder=5)
    ax.text(39.6, y_eq, r"$D_{ij}(C) = \sum w_u w_v [\min(p_i,p_j) - p_C] \geq 0$",
            ha="left", va="center", fontsize=7.9, fontweight="bold", color=COLORS["substitution"], zorder=5)
    ax.text(68.2, y_eq, ",", ha="left", va="center", fontsize=8.1, color=COLORS["ink"], zorder=5)
    ax.text(69.5, y_eq, r"$E_{ij}(C) = \sum w_u w_v [p_{ij} - \max(p_i,p_j)] \geq 0$",
            ha="left", va="center", fontsize=7.9, fontweight="bold", color="#1B5FA7", zorder=5)

    # =========================================================================
    # PANEL c (BOTTOM): Uncertainty analyses and order-free spatial typology
    # =========================================================================
    draw_section_header(
        ax, 29.8, "c",
        "Geospatial uncertainty analyses and order-free spatial typology",
        show_top_rule=True,
    )

    card_w = 23.2
    xs_cards = [1.6, 26.1, 50.6, 75.1]
    titles_c = [
        "1. Area-matched null",
        "2. Scale and grain tests",
        "3. Resistance transitions",
        "4. Order-free typology",
    ]
    for xc, tc in zip(xs_cards, titles_c):
        ax.add_patch(Rectangle(
            (xc, 2.2), card_w, 23.2, facecolor="white", edgecolor="#D2DAD7", lw=0.65, zorder=2
        ))
        ax.text(xc + card_w / 2, 24.3, tc, ha="center", va="top",
                fontsize=8.2, fontweight="bold", color=COLORS["ink"], zorder=4)

    # Card 1: Area-matched null inference
    xx = np.linspace(3.4, 23.0, 50)
    mu, sig = 11.8, 2.3
    yy = 9.8 + 8.4 * np.exp(-0.5 * ((xx - mu) / sig) ** 2)
    ax.fill_between(xx, 9.8, yy, color="#D8E0E2", alpha=0.88, zorder=3)
    ax.plot(xx, yy, color=COLORS["muted"], lw=1.0, zorder=4)
    ax.plot([3.4, 23.0], [9.8, 9.8], color=COLORS["ink"], lw=0.65, zorder=4)
    ax.plot([19.0, 19.0], [9.8, 18.6], color=COLORS["substitution"], lw=1.85, zorder=5)
    ax.text(11.8, 18.6, "Null (499×)", ha="center", va="bottom", fontsize=7.5, color=COLORS["muted"], zorder=5)
    ax.text(19.0, 18.8, "Obs.", ha="center", va="bottom", fontsize=7.6, color=COLORS["substitution"], fontweight="bold", zorder=5)
    ax.text(13.2, 5.8, "Fixed topology, ±2% area strata\nOverlap-cluster BH-FDR tests",
            ha="center", va="center", fontsize=7.4, color=COLORS["ink"], zorder=5)

    # Card 2: Scale and grain tests
    gx0, gy0, gsz = 27.7, 11.4, 6.8
    cols_3x3 = [COLORS["L1"], COLORS["L2"], COLORS["L2"],
                COLORS["L1"], "#606664", COLORS["L4"],
                COLORS["L2"], COLORS["L4"], COLORS["L4"]]
    for idx_c, cc in enumerate(cols_3x3):
        rr, cc_i = divmod(idx_c, 3)
        ax.add_patch(Rectangle((gx0 + cc_i * (gsz / 3), gy0 + rr * (gsz / 3)),
                               gsz / 3, gsz / 3, facecolor=cc, edgecolor="white", lw=0.5, zorder=4))
    ax.add_patch(Rectangle((gx0, gy0), gsz, gsz, facecolor="none", edgecolor=COLORS["ink"], lw=1.15, zorder=5))
    ax.text(gx0 + gsz + 1.2, 17.2, "10 m vs 30 m", ha="left", va="center", fontsize=7.9, fontweight="bold", color=COLORS["L2"], zorder=5)
    ax.text(gx0 + gsz + 1.2, 14.7, "24 graph defs", ha="left", va="center", fontsize=7.5, color=COLORS["ink"], zorder=5)
    ax.text(gx0 + gsz + 1.2, 12.2, "6–12 km buffers", ha="left", va="center", fontsize=7.5, color=COLORS["ink"], zorder=5)
    ax.text(37.7, 5.8, "Grain, topology, and window tests\nEqual-area EPSG:6933 grid",
            ha="center", va="center", fontsize=7.4, color=COLORS["ink"], zorder=5)

    # Card 3: Resistance transitions
    sx_c = np.linspace(52.8, 71.4, 24)
    tt_c = (sx_c - 52.8) / 18.6
    ax.add_patch(Rectangle((61.6, 9.8), 9.8, 9.8, facecolor="#F6EFEA", edgecolor="none", zorder=2))
    ax.plot([52.8, 71.4], [9.8, 9.8], color=COLORS["ink"], lw=0.65, zorder=3)
    ax.plot([52.8, 52.8], [9.8, 19.6], color=COLORS["ink"], lw=0.65, zorder=3)
    ax.plot(sx_c, 14.8 + 3.9 * tt_c, color=COLORS["L2"], lw=1.75, zorder=4)
    ax.plot(sx_c, 14.8 - 2.6 * tt_c, color=COLORS["L4"], lw=1.75, ls="--", zorder=4)
    ax.text(71.1, 19.0, "L2 on L4", ha="right", va="bottom", fontsize=7.4, color=COLORS["L2"], fontweight="bold", zorder=5)
    ax.text(71.1, 13.6, "L4 on L2", ha="right", va="bottom", fontsize=7.4, color=COLORS["L4"], fontweight="bold", zorder=5)
    ax.text(53.8, 10.2, "Sym.", ha="left", va="bottom", fontsize=6.9, color=COLORS["muted"], zorder=5)
    ax.text(71.0, 10.2, "Asym.", ha="right", va="bottom", fontsize=6.9, color=COLORS["substitution"], fontweight="bold", zorder=5)
    ax.text(62.2, 5.8, r"30-scenario ($\rho \times D_{50}$) grid" + "\nSymmetric to asymmetric shift",
            ha="center", va="center", fontsize=7.3, color=COLORS["ink"], zorder=5)

    # Card 4: Order-free typology
    bx0, by0, bw, bh = 76.8, 15.6, 19.8, 3.2
    diag_classes = [
        (0.24, "#B64F4A", "<10%"),
        (0.20, "#D18B43", "10–25"),
        (0.20, "#1B5FA7", "≥25%"),
        (0.18, "#8D9894", "Intact"),
        (0.18, "#238A82", "L3"),
    ]
    cur_x = bx0
    for frac, col, lbl in diag_classes:
        seg_w = bw * frac
        ax.add_patch(Rectangle((cur_x, by0), seg_w, bh, facecolor=col, edgecolor="white", lw=0.7, zorder=4))
        ax.text(cur_x + seg_w / 2, by0 + bh / 2, lbl, ha="center", va="center",
                fontsize=6.9, fontweight="bold", color="white", zorder=5)
        cur_x += seg_w
    ax.text(86.7, 12.6, "Redundant, partial, comp., core, L3",
            ha="center", va="center", fontsize=7.0, color=COLORS["muted"], zorder=5)
    ax.text(86.7, 5.8, "Symmetric lift and L3 thresholds\nIndependent of inclusion order",
            ha="center", va="center", fontsize=7.4, color=COLORS["ink"], zorder=5)

    export_figure(fig, OUT_FIG / "Fig01_framework")
    plt.close(fig)
    print("Saved Fig01_framework")


if __name__ == "__main__":
    main()
