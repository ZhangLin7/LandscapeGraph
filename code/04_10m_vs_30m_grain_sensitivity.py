"""Compare native 10 m and 30 m ESA WorldCover 2021 v200 equal-area (EPSG:6933)
connectivity graphs across a stratified sample of 40 URTZs."""
from __future__ import annotations

from math import factorial, floor
from pathlib import Path
import sys
import time

import geopandas as gpd
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.mask import mask
from rasterio.merge import merge as rasterio_merge
from rasterio.warp import Resampling, reproject
from scipy import ndimage, sparse, stats
from scipy.sparse.csgraph import connected_components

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

TARGET_CRS = "EPSG:6933"
PIXEL_10M = 10.0
PIXEL_AREA_10M = 100.0        # exact 100 m^2 per pixel
MIN_PATCH_AREA_M2 = 1000.0    # exact >= 10 contiguous 10 m pixels
CANDIDATES = (2, 3, 4, 5)
LEVELS = (1, 2, 3, 4, 5, 6)
SEED = 20261126

# ESA WorldCover 2021 v200 operational reclassification (Table S1)
RECLASS_LUT = np.zeros(256, dtype=np.uint8)
RECLASS_LUT[10] = 1   # Tree cover -> L1
RECLASS_LUT[90] = 1   # Herbaceous wetland -> L1
RECLASS_LUT[95] = 1   # Mangroves -> L1
RECLASS_LUT[20] = 2   # Shrubland -> L2
RECLASS_LUT[30] = 2   # Grassland -> L2
RECLASS_LUT[80] = 3   # Permanent water -> L3
RECLASS_LUT[40] = 4   # Cropland -> L4
RECLASS_LUT[60] = 5   # Bare / sparse -> L5
RECLASS_LUT[100] = 5  # Moss and lichen -> L5
RECLASS_LUT[50] = 6   # Built-up -> L6


def tile_urls_for_bounds(minx: float, miny: float, maxx: float, maxy: float) -> list[str]:
    lat_min = int(floor(miny / 3.0) * 3)
    lat_max = int(floor(maxy / 3.0) * 3)
    lon_min = int(floor(minx / 3.0) * 3)
    lon_max = int(floor(maxx / 3.0) * 3)
    urls = []
    for lat in range(lat_min, lat_max + 1, 3):
        for lon in range(lon_min, lon_max + 1, 3):
            tile = f"N{lat:02d}E{lon:03d}"
            urls.append(
                f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
            )
    return urls


def select_stratified_sample(n_total: int = 40) -> pd.DataFrame:
    eq = pd.read_csv(OUT_RES / "equal_area_urtz_summary.csv")
    rev = pd.read_csv(REV_RES / "urtz_revision_table.csv")[["Patch_ID", "critical"]]
    df = eq.merge(rev, on="Patch_ID", how="left")
    # Keep URTZs of reasonable size (< 450 km^2) so 10 m COG read stays crisp & fast,
    # while always including our 3 case-study URTZs (#113, #257, #43)
    must_ids = [113, 257, 43]
    rng = np.random.default_rng(SEED)

    quotas = {"L2": 18, "L4": 10, "L3": 4, "none": 8}
    selected_ids = list(must_ids)

    for crit, q in quotas.items():
        already = df[(df["Patch_ID"].isin(selected_ids)) & (df["critical"] == crit)]
        need = max(0, q - len(already))
        pool = df[
            (df["critical"] == crit)
            & (~df["Patch_ID"].isin(selected_ids))
            & (df["urtz_area_km2_eq6933"] <= 420.0)
        ].sort_values("lift_L2_L4", na_position="last")
        if len(pool) <= need:
            chosen = pool["Patch_ID"].tolist()
        else:
            # Quantile-stratified draw across the lift distribution within each class
            idx = np.linspace(0, len(pool) - 1, need, dtype=int)
            chosen = pool.iloc[idx]["Patch_ID"].tolist()
        selected_ids.extend(chosen)

    return df[df["Patch_ID"].isin(selected_ids)].sort_values("Patch_ID").reset_index(drop=True)


def contact_codes(
    node_map: np.ndarray,
    shifts: tuple[tuple[int, int], ...],
    base: int,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    h, w = node_map.shape
    for dr, dc in shifts:
        r0 = slice(0, h - dr) if dr >= 0 else slice(-dr, h)
        r1 = slice(dr, h) if dr >= 0 else slice(0, h + dr)
        c0 = slice(0, w - dc) if dc >= 0 else slice(-dc, w)
        c1 = slice(dc, w) if dc >= 0 else slice(0, w + dc)
        a = node_map[r0, c0]
        b = node_map[r1, c1]
        valid = (a > 0) & (b > 0) & (a != b)
        if not np.any(valid):
            continue
        av = a[valid].astype(np.int64, copy=False)
        bv = b[valid].astype(np.int64, copy=False)
        lo = np.minimum(av, bv)
        hi = np.maximum(av, bv)
        parts.append(lo * base + hi)
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts))


def relation_intersection_mass(
    labels_a: np.ndarray, labels_b: np.ndarray, core_w: np.ndarray
) -> float:
    _, inv_a = np.unique(labels_a, return_inverse=True)
    _, inv_b = np.unique(labels_b, return_inverse=True)
    base = int(inv_b.max()) + 1
    joint = inv_a.astype(np.int64) * base + inv_b.astype(np.int64)
    _, inv_j = np.unique(joint, return_inverse=True)
    comp_w = np.bincount(inv_j, weights=core_w)
    return float(np.sum(comp_w ** 2))


def process_one_10m(patch_id: int, geom4326, geom6933) -> dict[str, float | int | str]:
    t0 = time.time()
    buf_geom = geom4326.buffer(0.002)
    minx_ll, miny_ll, maxx_ll, maxy_ll = buf_geom.bounds
    urls = tile_urls_for_bounds(minx_ll, miny_ll, maxx_ll, maxy_ll)

    env_opts = dict(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_RETRY_DELAY="2",
    )
    with rasterio.Env(**env_opts):
        if len(urls) == 1:
            with rasterio.open(urls[0]) as src:
                raw_img, raw_tr = mask(src, [buf_geom], crop=True, filled=True, nodata=0)
                src_crs = src.crs
            raw_arr = raw_img[0]
        else:
            srcs = [rasterio.open(u) for u in urls]
            try:
                mosaic, raw_tr = rasterio_merge(srcs, bounds=(minx_ll, miny_ll, maxx_ll, maxy_ll), nodata=0)
                src_crs = srcs[0].crs
                raw_arr = mosaic[0]
            finally:
                for s in srcs:
                    s.close()

    # Reclassify raw ESA WorldCover codes to L1-L6 BEFORE reprojection
    lvl_ll = RECLASS_LUT[raw_arr]

    # Reproject to exact equal-area EPSG:6933 at native 10.0 m x 10.0 m
    minx, miny, maxx, maxy = geom6933.bounds
    minx = np.floor(minx / PIXEL_10M) * PIXEL_10M
    miny = np.floor(miny / PIXEL_10M) * PIXEL_10M
    maxx = np.ceil(maxx / PIXEL_10M) * PIXEL_10M
    maxy = np.ceil(maxy / PIXEL_10M) * PIXEL_10M
    w_px = int(round((maxx - minx) / PIXEL_10M))
    h_px = int(round((maxy - miny) / PIXEL_10M))
    dst_tr = rasterio.transform.from_origin(minx, maxy, PIXEL_10M, PIXEL_10M)

    dst = np.zeros((h_px, w_px), dtype=np.uint8)
    reproject(
        source=lvl_ll,
        destination=dst,
        src_transform=raw_tr,
        src_crs=src_crs,
        dst_transform=dst_tr,
        dst_crs=TARGET_CRS,
        resampling=Resampling.nearest,
        src_nodata=0,
        dst_nodata=0,
    )
    inside = ~geometry_mask([geom6933], out_shape=(h_px, w_px), transform=dst_tr, invert=False)
    dst[~inside] = 0

    total_pix = int((dst > 0).sum())
    rec: dict[str, float | int | str] = {
        "Patch_ID": int(patch_id),
        "n_tiles_10m": len(urls),
        "shape_10m": f"{h_px}x{w_px}",
        "urtz_area_km2_10m": total_pix * PIXEL_AREA_10M / 1e6,
    }
    for lvl in LEVELS:
        rec[f"pct_L{lvl}_10m"] = float((dst == lvl).sum() / total_pix) if total_pix > 0 else 0.0

    # Build Queen-8 patch graph retaining ONLY patches >= 1,000 m^2 (>= 10 pixels at 10 m)
    struct = np.ones((3, 3), dtype=np.uint8)
    node_map = np.zeros(dst.shape, dtype=np.int32)
    node_levels: list[np.ndarray] = []
    node_areas: list[np.ndarray] = []
    next_id = 1
    min_pix = int(round(MIN_PATCH_AREA_M2 / PIXEL_AREA_10M))  # 10 pixels = 1,000 m^2

    for lvl in LEVELS:
        labels, n_c = ndimage.label(dst == lvl, structure=struct)
        if n_c == 0:
            rec[f"patches_L{lvl}_10m"] = 0
            continue
        counts = np.bincount(labels.ravel())[1:].astype(np.int64)
        keep_ids = np.flatnonzero(counts >= min_pix) + 1
        rec[f"patches_L{lvl}_10m"] = int(len(keep_ids))
        if len(keep_ids) == 0:
            continue
        lut = np.zeros(n_c + 1, dtype=np.int32)
        lut[keep_ids] = np.arange(next_id, next_id + len(keep_ids), dtype=np.int32)
        mapped = lut[labels]
        m = mapped > 0
        node_map[m] = mapped[m]
        node_levels.append(np.full(len(keep_ids), lvl, dtype=np.uint8))
        node_areas.append(counts[keep_ids - 1].astype(np.float64) * PIXEL_AREA_10M)
        next_id += len(keep_ids)

    node_level = np.concatenate(node_levels)
    node_area = np.concatenate(node_areas)
    n_nodes = len(node_level)
    base = n_nodes + 1

    # Extract Queen-8 unique inter-patch edges directly on retained patches
    codes = contact_codes(node_map, ((0, 1), (1, 0), (1, 1), (1, -1)), base)
    eu = (codes // base - 1).astype(np.int32)
    ev = (codes % base - 1).astype(np.int32)

    core_idx = np.flatnonzero(node_level == 1)
    core_w = node_area[core_idx] / float(node_area[core_idx].sum())

    # Enumerate all 16 coalitions of L2..L5
    labels_by_mask: dict[int, np.ndarray] = {}
    pc_by_mask: dict[int, float] = {}
    for m_bits in range(16):
        active = {1}
        for bit, lvl in enumerate(CANDIDATES):
            if m_bits & (1 << bit):
                active.add(lvl)
        inc = np.isin(node_level, list(active))
        em = inc[eu] & inc[ev]
        adj = sparse.csr_matrix(
            (np.ones(int(em.sum()), dtype=np.int8), (eu[em], ev[em])),
            shape=(n_nodes, n_nodes),
        )
        _, lbl = connected_components(adj, directed=False)
        cl = lbl[core_idx]
        _, inv = np.unique(cl, return_inverse=True)
        cw = np.bincount(inv, weights=core_w)
        labels_by_mask[m_bits] = cl
        pc_by_mask[m_bits] = float(np.sum(cw ** 2))

    rec["CorePC_L1_10m"] = pc_by_mask[0]
    rec["CorePC_L1_L2_10m"] = pc_by_mask[1]
    rec["CorePC_L1_L4_10m"] = pc_by_mask[4]
    rec["CorePC_L1_L5_10m"] = pc_by_mask[15]

    n = len(CANDIDATES)
    for bit, lvl in enumerate(CANDIDATES):
        phi = 0.0
        for s_mask in range(16):
            if s_mask & (1 << bit):
                continue
            s_size = int(s_mask).bit_count()
            w = factorial(s_size) * factorial(n - s_size - 1) / factorial(n)
            phi += w * (pc_by_mask[s_mask | (1 << bit)] - pc_by_mask[s_mask])
        rec[f"phi_L{lvl}_10m"] = phi

    rec["top_shapley_10m"] = max(
        (f"L{lvl}" for lvl in CANDIDATES), key=lambda g: rec[f"phi_{g}_10m"]
    )
    g2 = pc_by_mask[1] - pc_by_mask[0]
    g4 = pc_by_mask[4] - pc_by_mask[0]
    g24 = pc_by_mask[5] - pc_by_mask[0]
    better = max(g2, g4)
    rec["lift_L2_L4_10m"] = (g24 / better - 1.0) if better > 1e-12 else np.nan

    # Exact Shapley-averaged D and E for L2+L4
    bi, bj = 0, 2  # L2 (bit 0) and L4 (bit 2)
    I_val = D_val = E_val = 0.0
    for c_mask in range(16):
        if (c_mask & (1 << bi)) or (c_mask & (1 << bj)):
            continue
        c_size = int(c_mask).bit_count()
        w = factorial(c_size) * factorial(n - c_size - 2) / factorial(n - 1)
        v_c = pc_by_mask[c_mask]
        v_i = pc_by_mask[c_mask | (1 << bi)]
        v_j = pc_by_mask[c_mask | (1 << bj)]
        v_ij = pc_by_mask[c_mask | (1 << bi) | (1 << bj)]
        m_ij = relation_intersection_mass(
            labels_by_mask[c_mask | (1 << bi)],
            labels_by_mask[c_mask | (1 << bj)],
            core_w,
        )
        I_val += w * (v_ij - v_i - v_j + v_c)
        D_val += w * (m_ij - v_c)
        E_val += w * (v_ij - v_i - v_j + m_ij)

    rec["I_L2_L4_10m"] = I_val
    rec["D_L2_L4_10m"] = D_val
    rec["E_L2_L4_10m"] = E_val
    rec["closure_err_10m"] = abs(I_val - (E_val - D_val))
    rec["dup_share_L2_L4_10m"] = D_val / (D_val + E_val) if (D_val + E_val) > 1e-12 else np.nan
    rec["elapsed_s"] = round(time.time() - t0, 2)
    return rec


def plot_10m_vs_30m(df: pd.DataFrame) -> None:
    fig = new_figure(190, 142)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.32, left=0.09, right=0.97, top=0.94, bottom=0.10)

    # (a) Shapley contributions 10 m vs 30 m (L2 & L4)
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(df["phi_L2"], df["phi_L2_10m"], s=24, color=COLORS["L2"], alpha=0.82,
               edgecolor="white", linewidth=0.4, label="L2 Shrub–grass")
    ax.scatter(df["phi_L4"], df["phi_L4_10m"], s=24, color=COLORS["L4"], alpha=0.82,
               edgecolor="white", linewidth=0.4, marker="^", label="L4 Cropland")
    lim = max(df[["phi_L2", "phi_L4", "phi_L2_10m", "phi_L4_10m"]].max()) * 1.05
    ax.plot([0, lim], [0, lim], color=COLORS["muted"], lw=0.8, ls="--")
    r_l2 = stats.spearmanr(df["phi_L2"], df["phi_L2_10m"]).statistic
    r_l4 = stats.spearmanr(df["phi_L4"], df["phi_L4_10m"]).statistic
    top_agree = (df["top_shapley_group"] == df["top_shapley_10m"]).mean() * 100.0
    ax.text(
        0.04, 0.95,
        f"L2 Spearman ρ = {r_l2:.3f}\nL4 Spearman ρ = {r_l4:.3f}\nTop agreement = {top_agree:.1f}%",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.4, color=COLORS["ink"],
    )
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("30 m equal-area Shapley contribution")
    ax.set_ylabel("10 m native equal-area Shapley contribution")
    clean_axis(ax, grid_axis="both")
    ax.legend(loc="lower right", fontsize=6.4)
    panel_label(ax, "a", x=-0.17, y=1.04)

    # (b) Duplicate share 10 m vs 30 m paired comparison
    ax = fig.add_subplot(gs[0, 1])
    sub_d = df[["dup_share_L2_L4", "dup_share_L2_L4_10m"]].dropna() * 100.0
    for x30, x10 in zip(sub_d["dup_share_L2_L4"], sub_d["dup_share_L2_L4_10m"]):
        ax.plot([0, 1], [x30, x10], color=COLORS["grid"], lw=0.6, alpha=0.8, zorder=1)
    ax.scatter(np.zeros(len(sub_d)), sub_d["dup_share_L2_L4"], s=20, color=COLORS["muted"],
               edgecolor="white", linewidth=0.35, zorder=3)
    ax.scatter(np.ones(len(sub_d)), sub_d["dup_share_L2_L4_10m"], s=20, color=COLORS["substitution"],
               edgecolor="white", linewidth=0.35, zorder=3)
    m30, m10 = sub_d["dup_share_L2_L4"].median(), sub_d["dup_share_L2_L4_10m"].median()
    ax.hlines([m30], -0.18, 0.18, colors=COLORS["ink"], lw=2.0, zorder=4)
    ax.hlines([m10], 0.82, 1.18, colors=COLORS["ink"], lw=2.0, zorder=4)
    ax.text(0, 62, f"median\n{m30:.1f}%", ha="center", va="bottom", fontsize=6.4, color=COLORS["ink"])
    ax.text(1, 62, f"median\n{m10:.1f}%", ha="center", va="bottom", fontsize=6.4, color=COLORS["substitution"], fontweight="bold")
    ax.set_xticks([0, 1], ["30 m (EPSG:6933)", "10 m native (EPSG:6933)"])
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(58, 102)
    ax.set_ylabel(r"Duplicate reconnection share $D/(D+E)$ (%)")
    clean_axis(ax, grid_axis="y")
    panel_label(ax, "b", x=-0.17, y=1.04)

    # (c) Symmetric lift 10 m vs 30 m
    ax = fig.add_subplot(gs[1, 0])
    sub_l = df[["lift_L2_L4", "lift_L2_L4_10m"]].dropna() * 100.0
    x30 = np.clip(sub_l["lift_L2_L4"].to_numpy(), 0, 50)
    x10 = np.clip(sub_l["lift_L2_L4_10m"].to_numpy(), 0, 50)
    ax.scatter(x30, x10, s=24, color=COLORS["substitution"], alpha=0.82, edgecolor="white", linewidth=0.4)
    ax.plot([0, 50], [0, 50], color=COLORS["muted"], lw=0.8, ls="--")
    ax.axvline(10, color=COLORS["grid"], lw=0.8, ls=":")
    ax.axhline(10, color=COLORS["grid"], lw=0.8, ls=":")
    rl = stats.spearmanr(sub_l["lift_L2_L4"], sub_l["lift_L2_L4_10m"]).statistic
    b10_30 = (sub_l["lift_L2_L4"] < 10).mean() * 100.0
    b10_10 = (sub_l["lift_L2_L4_10m"] < 10).mean() * 100.0
    ax.text(
        0.04, 0.95,
        f"Spearman ρ = {rl:.3f}\n30 m: med {sub_l['lift_L2_L4'].median():.1f}% ({b10_30:.0f}% <10%)\n"
        f"10 m: med {sub_l['lift_L2_L4_10m'].median():.1f}% ({b10_10:.0f}% <10%)",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.2, color=COLORS["ink"],
    )
    ax.set_xlim(-1, 52)
    ax.set_ylim(-1, 52)
    ax.set_xlabel("30 m symmetric lift (%, capped at 50%)")
    ax.set_ylabel("10 m native symmetric lift (%, capped at 50%)")
    clean_axis(ax, grid_axis="both")
    panel_label(ax, "c", x=-0.17, y=1.04)

    # (d) Land-cover area-share agreement (including fine linear L6 Built-up)
    ax = fig.add_subplot(gs[1, 1])
    lvls = ["L1", "L2", "L4", "L3", "L5", "L6"]
    lbls = ["L1 Core", "L2 Shrub", "L4 Crop", "L3 Water", "L5 Bare", "L6 Built-up"]
    med30 = [df[f"pct_{g}"].median() * 100 for g in lvls]
    med10 = [df[f"pct_{g}_10m"].median() * 100 for g in lvls]
    xp = np.arange(len(lvls))
    w = 0.36
    ax.bar(xp - w / 2, med30, w, color=COLORS["muted"], label="30 m (EPSG:6933)")
    ax.bar(xp + w / 2, med10, w, color=COLORS["L2"], label="10 m native (EPSG:6933)")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 100)
    ax.set_xticks(xp, lbls, rotation=20, ha="right")
    ax.set_ylabel("Median URTZ area share (%, log scale)")
    clean_axis(ax, grid_axis="y")
    ax.legend(loc="upper right", fontsize=6.4)
    panel_label(ax, "d", x=-0.17, y=1.04)

    export_figure(fig, OUT_FIG / "Fig_10m_vs_30m_Grain_Sensitivity")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    sample = select_stratified_sample(40)
    urtz = gpd.read_file(ORIG_DATA / "spatial" / "URTZ_mapping_boundaries_405.gpkg")
    urtz["Patch_ID"] = urtz["Patch_ID"].astype(int)
    urtz_eq = urtz.to_crs(TARGET_CRS)

    geom_map_ll = dict(zip(urtz["Patch_ID"], urtz.geometry))
    geom_map_eq = dict(zip(urtz_eq["Patch_ID"], urtz_eq.geometry))
    pids = sample["Patch_ID"].astype(int).tolist()

    print(f"Running native 10 m ESA WorldCover COG check on n = {len(pids)} stratified URTZs...")
    rows = Parallel(n_jobs=4, backend="loky")(
        delayed(process_one_10m)(pid, geom_map_ll[pid], geom_map_eq[pid])
        for pid in pids
    )
    res10 = pd.DataFrame(rows)
    merged = sample.merge(res10, on="Patch_ID", how="inner")
    merged.to_csv(OUT_RES / "grain_10m_vs_30m_paired_40urtz.csv", index=False)

    # Summary statistics table
    sub_d = merged[["dup_share_L2_L4", "dup_share_L2_L4_10m"]].dropna()
    sub_l = merged[["lift_L2_L4", "lift_L2_L4_10m"]].dropna()
    sum_rows = [
        ("Sample size (stratified URTZs)", len(merged), len(merged), np.nan),
        ("phi_L2 median", merged["phi_L2"].median(), merged["phi_L2_10m"].median(),
         stats.spearmanr(merged["phi_L2"], merged["phi_L2_10m"]).statistic),
        ("phi_L4 median", merged["phi_L4"].median(), merged["phi_L4_10m"].median(),
         stats.spearmanr(merged["phi_L4"], merged["phi_L4_10m"]).statistic),
        ("Top contributor agreement (%)", 100.0,
         (merged["top_shapley_group"] == merged["top_shapley_10m"]).mean() * 100.0, np.nan),
        ("Duplicate share D/(D+E) median (%)", sub_d["dup_share_L2_L4"].median() * 100,
         sub_d["dup_share_L2_L4_10m"].median() * 100,
         stats.spearmanr(sub_d["dup_share_L2_L4"], sub_d["dup_share_L2_L4_10m"]).statistic),
        ("Symmetric lift median (%)", sub_l["lift_L2_L4"].median() * 100,
         sub_l["lift_L2_L4_10m"].median() * 100,
         stats.spearmanr(sub_l["lift_L2_L4"], sub_l["lift_L2_L4_10m"]).statistic),
        ("Share with lift < 10% (%)", (sub_l["lift_L2_L4"] < 0.10).mean() * 100,
         (sub_l["lift_L2_L4_10m"] < 0.10).mean() * 100, np.nan),
        ("Share with lift < 25% (%)", (sub_l["lift_L2_L4"] < 0.25).mean() * 100,
         (sub_l["lift_L2_L4_10m"] < 0.25).mean() * 100, np.nan),
        ("L6 Built-up area share median (%)", merged["pct_L6"].median() * 100,
         merged["pct_L6_10m"].median() * 100,
         stats.spearmanr(merged["pct_L6"], merged["pct_L6_10m"]).statistic),
        ("Max numerical closure |I-(E-D)|", float(merged["closure_err_L2_L4"].max()),
         float(merged["closure_err_10m"].max()), np.nan),
    ]
    sum_df = pd.DataFrame(sum_rows, columns=["Metric", "Grid_30m_EPSG6933", "Native_10m_EPSG6933", "Spearman_rho"])
    sum_df.to_csv(OUT_RES / "grain_10m_vs_30m_summary.csv", index=False)

    plot_10m_vs_30m(merged)
    print(f"Completed native 10 m vs 30 m check (n={len(merged)}) in {time.time() - t0:.1f}s")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
