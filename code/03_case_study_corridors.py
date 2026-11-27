"""Extract routed reconnection corridors for representative URTZs (#113, #257, #43)
in equal-area EPSG:6933 (30 m)."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import sys

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from figure_style import COLORS, export_figure, new_figure, panel_label  # noqa: E402

ORIG_DATA = ROOT / "data"
OUT_ROOT = ROOT
OUT_RES = OUT_ROOT / "results"
OUT_FIG = OUT_ROOT / "figures"
CACHE = OUT_ROOT / "cache_eq6933"

CASE_SPECS = [
    {
        "patch_id": 113,
        "title": "Substitution hotspot (URTZ #113)\nL2-critical: D >> E",
        "mode": "L2_L4",
    },
    {
        "patch_id": 257,
        "title": "Joint-emergent complementarity (URTZ #257)\nBoth L2 and L4 required: E >> D",
        "mode": "L2_L4",
    },
    {
        "patch_id": 43,
        "title": "Distinct riparian corridor (URTZ #43)\nL3-critical: water bridges core",
        "mode": "L3",
    },
]


def load_case_data(patch_id: int):
    z = np.load(CACHE / f"urtz_{patch_id}_eq6933.npz")
    arr = z["raster"]
    ox = float(z["origin_x"][0])
    oy = float(z["origin_y"][0])
    px = float(z["pixel_size"][0])
    h, w = arr.shape
    extent = (ox, ox + w * px, oy - h * px, oy)
    return arr, ox, oy, px, extent


def core_components_on_raster(arr: np.ndarray, active_levels: set[int]):
    """Return (l1_compact, retained_l1_areas, comp_of_l1, mask_active) for a coalition."""
    struct = np.ones((3, 3), dtype=np.uint8)
    mask_active = np.zeros(arr.shape, dtype=bool)
    l1_lbl, n_l1 = ndimage.label(arr == 1, structure=struct)
    l1_counts = np.bincount(l1_lbl.ravel())[1:] if n_l1 > 0 else np.empty(0, dtype=np.int64)
    valid_l1 = np.flatnonzero(l1_counts >= 2) + 1
    l1_keep_mask = np.isin(l1_lbl, valid_l1)
    mask_active |= l1_keep_mask

    for lvl in active_levels:
        if lvl == 1:
            continue
        lbl, n_c = ndimage.label(arr == lvl, structure=struct)
        if n_c == 0:
            continue
        cnt = np.bincount(lbl.ravel())[1:]
        keep = np.flatnonzero(cnt >= 2) + 1
        mask_active |= np.isin(lbl, keep)

    comp_map, _ = ndimage.label(mask_active, structure=struct)
    lut = np.full(n_l1 + 1, -1, dtype=np.int32)
    lut[valid_l1] = np.arange(len(valid_l1), dtype=np.int32)
    l1_compact = np.where(l1_keep_mask, lut[l1_lbl], -1)
    rows, cols = np.nonzero(l1_compact >= 0)
    p_ids = l1_compact[rows, cols]
    _, first_idx = np.unique(p_ids, return_index=True)
    comp_of_l1 = comp_map[rows[first_idx], cols[first_idx]]
    areas = l1_counts[valid_l1 - 1].astype(np.float64) * 900.0
    return l1_compact, areas, comp_of_l1, mask_active


def trace_real_matrix_path(
    l1_compact: np.ndarray,
    patch_u: int,
    patch_v: int,
    passable_mask: np.ndarray,
    ox: float,
    oy: float,
    px: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Multi-source BFS from boundary of patch_u to patch_v strictly within
    passable_mask, returning smoothed real-world (x, y) path coordinates."""
    h, w = l1_compact.shape
    mask_u = l1_compact == patch_u
    mask_v = l1_compact == patch_v
    # Restrict search to boundary pixels of patch_u touching passable_mask
    dil_u = ndimage.binary_dilation(mask_u, structure=np.ones((3, 3), dtype=bool))
    seed_mask = mask_u & ndimage.binary_dilation(passable_mask & (~mask_u), structure=np.ones((3, 3), dtype=bool))
    sr, sc = np.nonzero(seed_mask)
    if len(sr) == 0:
        sr, sc = np.nonzero(mask_u)
    if len(sr) == 0:
        return None

    parent_r = np.full((h, w), -1, dtype=np.int16)
    parent_c = np.full((h, w), -1, dtype=np.int16)
    visited = np.zeros((h, w), dtype=bool)

    q = deque()
    for r, c in zip(sr, sc):
        ri, ci = int(r), int(c)
        visited[ri, ci] = True
        q.append((ri, ci))

    target = None
    nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    while q:
        r, c = q.popleft()
        if mask_v[r, c]:
            target = (r, c)
            break
        for dr, dc in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and passable_mask[nr, nc]:
                visited[nr, nc] = True
                parent_r[nr, nc] = r
                parent_c[nr, nc] = c
                q.append((nr, nc))

    if target is None:
        return None

    path_r, path_c = [], []
    cur = target
    while cur[0] >= 0:
        path_r.append(cur[0])
        path_c.append(cur[1])
        pr, pc = int(parent_r[cur[0], cur[1]]), int(parent_c[cur[0], cur[1]])
        if pr < 0:
            break
        cur = (pr, pc)

    xs = ox + (np.asarray(path_c[::-1], dtype=np.float64) + 0.5) * px
    ys = oy - (np.asarray(path_r[::-1], dtype=np.float64) + 0.5) * px
    # Light endpoint-preserving smoothing for cartographic clarity
    if len(xs) >= 7:
        k = np.array([1, 2, 3, 2, 1], dtype=np.float64)
        k /= k.sum()
        xs_s = np.convolve(np.pad(xs, 2, mode="edge"), k, mode="valid")
        ys_s = np.convolve(np.pad(ys, 2, mode="edge"), k, mode="valid")
        xs_s[0], xs_s[-1] = xs[0], xs[-1]
        ys_s[0], ys_s[-1] = ys[0], ys[-1]
        xs, ys = xs_s, ys_s
    return xs, ys


def nearest_boundary_dist(l1_compact: np.ndarray, patch_a: int, patch_b: int, px: float) -> float:
    ra, ca = np.nonzero(l1_compact == patch_a)
    rb, cb = np.nonzero(l1_compact == patch_b)
    if len(ra) > 2500:
        s = max(1, len(ra) // 2500)
        ra, ca = ra[::s], ca[::s]
    if len(rb) > 2500:
        s = max(1, len(rb) // 2500)
        rb, cb = rb[::s], cb[::s]
    tree = cKDTree(np.column_stack([rb, cb]))
    dists, _ = tree.query(np.column_stack([ra, ca]), k=1)
    return float(dists.min() * px)


def add_local_scalebar(ax, extent, length_km=3.0):
    x0, x1, y0, y1 = extent
    w = x1 - x0
    h = y1 - y0
    sx0 = x0 + 0.05 * w
    sx1 = sx0 + length_km * 1000.0
    sy = y0 + 0.06 * h
    ax.plot([sx0, sx1], [sy, sy], color=COLORS["ink"], lw=1.6, solid_capstyle="butt", zorder=10)
    ax.plot([sx0, sx0], [sy - 0.012 * h, sy + 0.012 * h], color=COLORS["ink"], lw=0.9, zorder=10)
    ax.plot([sx1, sx1], [sy - 0.012 * h, sy + 0.012 * h], color=COLORS["ink"], lw=0.9, zorder=10)
    ax.text(
        (sx0 + sx1) / 2, sy + 0.02 * h, f"{length_km:.0f} km",
        ha="center", va="bottom", fontsize=6.5, fontweight="bold",
        color=COLORS["ink"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=0.6), zorder=11,
    )


def extract_routed_backbone(
    l1_compact: np.ndarray,
    areas: np.ndarray,
    comp_l1: np.ndarray,
    comp_l2: np.ndarray,
    comp_l4: np.ndarray,
    comp_l24: np.ndarray,
    comp_l3: np.ndarray,
    mask_l2: np.ndarray,
    mask_l4: np.ndarray,
    mask_l24: np.ndarray,
    mask_l3: np.ndarray,
    ox: float,
    oy: float,
    px: float,
    mode: str,
    top_n: int = 16,
):
    total_a = float(areas.sum())
    order = np.argsort(areas)[::-1]
    focal = order[: min(top_n, len(order))]
    w_f = areas[focal] / total_a

    candidates = []
    for i_idx in range(len(focal)):
        u = int(focal[i_idx])
        for j_idx in range(i_idx + 1, len(focal)):
            v = int(focal[j_idx])
            if comp_l1[u] == comp_l1[v]:
                continue
            c2 = comp_l2[u] == comp_l2[v]
            c4 = comp_l4[u] == comp_l4[v]
            c24 = comp_l24[u] == comp_l24[v]
            c3 = comp_l3[u] == comp_l3[v]

            ltype = None
            if mode == "L3":
                if c3 and not (c2 or c4):
                    ltype = "L3_only"
                elif c2 and c4:
                    ltype = "D"
                elif c24 and not c2 and not c4:
                    ltype = "E"
            else:
                if c2 and c4:
                    ltype = "D"
                elif c24 and not c2 and not c4:
                    ltype = "E"
                elif c2 and not c4:
                    ltype = "L2_only"
                elif c4 and not c2:
                    ltype = "L4_only"
            if ltype is None:
                continue
            mass = float(2.0 * w_f[i_idx] * w_f[j_idx])
            dist = nearest_boundary_dist(l1_compact, u, v, px)
            candidates.append((ltype, mass, dist, i_idx, j_idx, u, v))

    candidates.sort(key=lambda x: x[1] / (x[2] + 300.0), reverse=True)
    parent = list(range(len(focal)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    routed = []
    for ltype, mass, dist, i_idx, j_idx, u, v in candidates:
        ri, rj = find(i_idx), find(j_idx)
        if ri != rj:
            parent[ri] = rj
        elif len(routed) < 16 and mass > 0.04 and dist < 2000.0:
            pass
        else:
            continue

        pmask = {
            "D": mask_l24,
            "E": mask_l24,
            "L2_only": mask_l2,
            "L4_only": mask_l4,
            "L3_only": mask_l3,
        }[ltype]
        path = trace_real_matrix_path(l1_compact, u, v, pmask, ox, oy, px)
        if path is not None:
            routed.append((ltype, mass, path[0], path[1]))
    return routed


def main() -> None:
    eq = pd.read_csv(OUT_RES / "equal_area_urtz_summary.csv").set_index("Patch_ID")
    urtz_gdf = gpd.read_file(ORIG_DATA / "spatial" / "URTZ_mapping_boundaries_405.gpkg").to_crs("EPSG:6933")
    urban_gdf = gpd.read_file(ORIG_DATA / "spatial" / "Urban_mapping_boundaries_valid_405.gpkg").to_crs("EPSG:6933")
    urtz_gdf["Patch_ID"] = urtz_gdf["Patch_ID"].astype(int)
    urban_gdf["Patch_ID"] = urban_gdf["Patch_ID"].astype(int)

    lc_cmap = ListedColormap([
        "#FFFFFF",
        COLORS["L1"],
        COLORS["L2"],
        COLORS["L3"],
        COLORS["L4"],
        COLORS["L5"],
        "#4E5452",
    ])
    bg_cmap = ListedColormap([
        "#FFFFFF",
        "#204A3A",
        "#CBE7E4",
        "#9BC8EB",
        "#F2DEC3",
        "#ECEAF0",
        "#D8DCDC",
    ])
    link_styles = {
        "D": ("#C0392B", "-"),
        "E": ("#1B5FA7", "-"),
        "L2_only": ("#157A72", "--"),
        "L4_only": ("#C77924", "--"),
        "L3_only": ("#1B6EC2", "-"),
    }

    fig = new_figure(190, 152)
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[1.0, 1.0],
        hspace=0.12, wspace=0.07,
        left=0.015, right=0.985, top=0.91, bottom=0.22,
    )

    for col_idx, spec in enumerate(CASE_SPECS):
        pid = spec["patch_id"]
        row_stat = eq.loc[pid]
        arr, ox, oy, px, extent = load_case_data(pid)
        u_poly = urtz_gdf[urtz_gdf["Patch_ID"] == pid]
        b_poly = urban_gdf[urban_gdf["Patch_ID"] == pid]

        l1_compact, areas, comp_l1, _ = core_components_on_raster(arr, {1})
        _, _, comp_l2, mask_l2 = core_components_on_raster(arr, {1, 2})
        _, _, comp_l4, mask_l4 = core_components_on_raster(arr, {1, 4})
        _, _, comp_l24, mask_l24 = core_components_on_raster(arr, {1, 2, 4})
        _, _, comp_l3, mask_l3 = core_components_on_raster(arr, {1, 3})

        routed = extract_routed_backbone(
            l1_compact, areas, comp_l1, comp_l2, comp_l4, comp_l24, comp_l3,
            mask_l2, mask_l4, mask_l24, mask_l3, ox, oy, px, spec["mode"], top_n=16
        )

        # Top row
        ax_top = fig.add_subplot(gs[0, col_idx])
        ax_top.imshow(arr, cmap=lc_cmap, vmin=0, vmax=6, extent=extent, interpolation="nearest", zorder=1)
        u_poly.boundary.plot(ax=ax_top, color=COLORS["ink"], lw=0.8, zorder=3)
        if len(b_poly):
            b_poly.plot(ax=ax_top, facecolor="white", edgecolor=COLORS["ink"], lw=0.6, hatch="///", alpha=0.9, zorder=4)
        ax_top.set_xlim(extent[0], extent[1])
        ax_top.set_ylim(extent[2], extent[3])
        ax_top.set_aspect("equal")
        ax_top.set_axis_off()
        ax_top.set_title(spec["title"], fontsize=7.6, fontweight="bold", pad=4, color=COLORS["ink"])
        span_km = (extent[1] - extent[0]) / 1000.0
        sb_km = 5.0 if span_km > 18 else (3.0 if span_km > 11 else 2.0)
        add_local_scalebar(ax_top, extent, length_km=sb_km)
        panel_label(ax_top, chr(ord("a") + col_idx), x=0.01, y=0.93)

        # Bottom row
        ax_bot = fig.add_subplot(gs[1, col_idx])
        ax_bot.imshow(arr, cmap=bg_cmap, vmin=0, vmax=6, extent=extent, interpolation="nearest", zorder=1)
        u_poly.boundary.plot(ax=ax_bot, color=COLORS["muted"], lw=0.65, zorder=2)
        if len(b_poly):
            b_poly.plot(ax=ax_bot, facecolor="white", edgecolor=COLORS["muted"], lw=0.5, zorder=3)

        # Draw routed real bridging corridors (weak links first, strongest on top)
        for ltype, mass, xs, ys in sorted(routed, key=lambda x: x[1]):
            color, ls = link_styles[ltype]
            lw = float(np.clip(1.0 + 3.0 * np.sqrt(mass), 1.1, 3.2))
            ax_bot.plot(xs, ys, color="white", lw=lw + 1.4, ls="-", alpha=0.92, solid_capstyle="round", zorder=5)
            ax_bot.plot(xs, ys, color=color, lw=lw, ls=ls, alpha=0.96, solid_capstyle="round", zorder=6)
            ax_bot.scatter([xs[0], xs[-1]], [ys[0], ys[-1]], s=11, facecolor=color, edgecolor="white", linewidth=0.5, zorder=7)

        ax_bot.set_xlim(extent[0], extent[1])
        ax_bot.set_ylim(extent[2], extent[3])
        ax_bot.set_aspect("equal")
        ax_bot.set_axis_off()
        panel_label(ax_bot, chr(ord("d") + col_idx), x=0.01, y=0.93)

        if spec["mode"] == "L2_L4":
            badge = (
                f"CorePC: L1 = {row_stat['CorePC_L1']:.2f} → L1+L2+L4 = {row_stat['CorePC_L1_L2_L3_L4']:.2f}\n"
                f"D = {row_stat['D_empty_L2_L4']:.3f}  |  E = {row_stat['E_empty_L2_L4']:.3f}\n"
                f"Lift = +{row_stat['lift_L2_L4']*100:.1f}%"
            )
        else:
            badge = (
                f"CorePC: L1 = {row_stat['CorePC_L1']:.2f} → +L3 = {row_stat['CorePC_L1']+row_stat['gain_L3']:.2f}\n"
                f"Gain: L3 = +{row_stat['gain_L3']:.2f} vs L2 = +{row_stat['gain_L2']:.3f}, L4 = +{row_stat['gain_L4']:.3f}\n"
                f"Water area share = {row_stat['pct_L3']*100:.1f}%"
            )
        ax_bot.text(
            0.50, -0.04, badge,
            transform=ax_bot.transAxes, ha="center", va="top", fontsize=6.4,
            color=COLORS["ink"],
            bbox=dict(facecolor="#F7F8F7", edgecolor=COLORS["grid"], linewidth=0.5, boxstyle="round,pad=0.38"),
        )

    lc_handles = [
        Patch(facecolor=COLORS["L1"], label="L1 Forest core"),
        Patch(facecolor=COLORS["L2"], label="L2 Shrub–grass"),
        Patch(facecolor=COLORS["L4"], label="L4 Cropland"),
        Patch(facecolor=COLORS["L3"], label="L3 Water"),
        Patch(facecolor=COLORS["L5"], label="L5 Sparse/bare"),
        Patch(facecolor="white", edgecolor=COLORS["ink"], hatch="///", label="Urban core"),
    ]
    link_handles = [
        Line2D([0], [0], color="#C0392B", lw=2.0, ls="-", label="Duplicate D (L2 or L4)"),
        Line2D([0], [0], color="#1B5FA7", lw=2.0, ls="-", label="Joint-emergent E (L2 & L4)"),
        Line2D([0], [0], color="#157A72", lw=1.6, ls="--", label="L2-only bridge"),
        Line2D([0], [0], color="#C77924", lw=1.6, ls="--", label="L4-only bridge"),
        Line2D([0], [0], color="#1B6EC2", lw=2.0, ls="-", label="Water-unique (L3) bridge"),
    ]
    fig.legend(handles=lc_handles, loc="lower center", bbox_to_anchor=(0.5, 0.052),
               ncol=6, fontsize=6.5, frameon=False, handletextpad=0.4, columnspacing=1.0)
    fig.legend(handles=link_handles, loc="lower center", bbox_to_anchor=(0.5, 0.014),
               ncol=5, fontsize=6.5, frameon=False, handletextpad=0.4, columnspacing=1.0)

    export_figure(fig, OUT_FIG / "Fig_Spatial_D_vs_E_Cases")
    plt.close(fig)
    print("Wrote polished Fig_Spatial_D_vs_E_Cases to", OUT_FIG)


if __name__ == "__main__":
    main()
