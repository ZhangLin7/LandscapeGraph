"""Compute fixed-core connectivity, exact Shapley contributions, pairwise interactions,
and relation-level D/E decomposition in equal-area EPSG:6933 (30 m) across 405 URTZs."""
from __future__ import annotations

from math import factorial
from pathlib import Path
import time

import geopandas as gpd
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.mask import mask
from rasterio.warp import Resampling, reproject
from scipy import ndimage, sparse, stats
from scipy.sparse.csgraph import connected_components


ROOT = Path(__file__).resolve().parents[1]
ORIG_DATA = ROOT / "data"
REV_RES = ROOT / "results"
OUT_ROOT = ROOT
OUT_RES = OUT_ROOT / "results"
OUT_CACHE = OUT_ROOT / "cache_eq6933"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_CACHE.mkdir(parents=True, exist_ok=True)

TARGET_CRS = "EPSG:6933"
PIXEL_SIZE_M = 30.0
PIXEL_AREA_M2 = PIXEL_SIZE_M * PIXEL_SIZE_M  # exact 900.0 m^2
MIN_PATCH_AREA_M2 = 1000.0  # >= 2 pixels (1,800 m^2)
LEVELS = (1, 2, 3, 4, 5, 6)
CANDIDATES = (2, 3, 4, 5)
PAIRS = ((2, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 5))
N_BOOT = 2000
SEED = 20261125


def contact_codes(
    node_map: np.ndarray,
    shifts: tuple[tuple[int, int], ...],
    base: int,
) -> tuple[np.ndarray, np.ndarray]:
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
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts), return_counts=True)


def build_equal_area_graph(level_arr: np.ndarray) -> dict[str, np.ndarray]:
    structure = np.ones((3, 3), dtype=np.uint8)
    node_map = np.zeros(level_arr.shape, dtype=np.int32)
    node_levels: list[np.ndarray] = []
    node_pix: list[np.ndarray] = []
    next_id = 1
    for lvl in LEVELS:
        labels, n_comp = ndimage.label(level_arr == lvl, structure=structure)
        if n_comp == 0:
            continue
        counts = np.bincount(labels.ravel())[1:].astype(np.int64)
        lookup = np.zeros(n_comp + 1, dtype=np.int32)
        lookup[1:] = np.arange(next_id, next_id + n_comp, dtype=np.int32)
        m = labels > 0
        node_map[m] = lookup[labels[m]]
        node_levels.append(np.full(n_comp, lvl, dtype=np.uint8))
        node_pix.append(counts)
        next_id += n_comp

    node_level = np.concatenate(node_levels)
    node_pixel_count = np.concatenate(node_pix)
    node_area_m2 = node_pixel_count.astype(np.float64) * PIXEL_AREA_M2
    base = len(node_level) + 1

    card_c, card_n = contact_codes(node_map, ((0, 1), (1, 0)), base)
    diag_c, diag_n = contact_codes(node_map, ((1, 1), (1, -1)), base)
    all_c = np.union1d(card_c, diag_c)
    card_all = np.zeros(len(all_c), dtype=np.int64)
    diag_all = np.zeros(len(all_c), dtype=np.int64)
    if len(card_c):
        card_all[np.searchsorted(all_c, card_c)] = card_n
    if len(diag_c):
        diag_all[np.searchsorted(all_c, diag_c)] = diag_n

    return {
        "node_level": node_level,
        "node_pixel_count": node_pixel_count,
        "node_area_m2": node_area_m2,
        "edge_u": (all_c // base - 1).astype(np.int32),
        "edge_v": (all_c % base - 1).astype(np.int32),
        "edge_cardinal": card_all,
        "edge_diagonal": diag_all,
    }


def core_components_for_coalition(
    n_nodes: int,
    node_level: np.ndarray,
    valid_node: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    active_levels: set[int],
    core_idx: np.ndarray,
) -> np.ndarray:
    inc = valid_node & np.isin(node_level, list(active_levels))
    e_mask = inc[edge_u] & inc[edge_v]
    eu = edge_u[e_mask]
    ev = edge_v[e_mask]
    adj = sparse.csr_matrix(
        (np.ones(len(eu), dtype=np.int8), (eu, ev)),
        shape=(n_nodes, n_nodes),
    )
    _, labels = connected_components(adj, directed=False)
    return labels[core_idx]


def core_pc_from_labels(core_labels: np.ndarray, core_w: np.ndarray) -> tuple[float, float, int]:
    _, inv = np.unique(core_labels, return_inverse=True)
    comp_w = np.bincount(inv, weights=core_w)
    return float(np.sum(comp_w ** 2)), float(comp_w.max()), int(len(comp_w))


def relation_intersection_mass(
    labels_a: np.ndarray, labels_b: np.ndarray, core_w: np.ndarray
) -> float:
    """Exact CorePC mass of core-patch pairs connected in BOTH graph A and graph B."""
    _, inv_a = np.unique(labels_a, return_inverse=True)
    _, inv_b = np.unique(labels_b, return_inverse=True)
    base = int(inv_b.max()) + 1
    joint = inv_a.astype(np.int64) * base + inv_b.astype(np.int64)
    _, inv_j = np.unique(joint, return_inverse=True)
    comp_w = np.bincount(inv_j, weights=core_w)
    return float(np.sum(comp_w ** 2))


def process_one_urtz(
    patch_id: int,
    geom4326,
    geom6933,
    raster_path: str,
) -> dict[str, float | int | str]:
    with rasterio.open(raster_path) as src:
        out_img, out_tr = mask(
            src, [geom4326.buffer(0.002)], crop=True, filled=True, nodata=0
        )
        src_crs = src.crs

    minx, miny, maxx, maxy = geom6933.bounds
    minx = np.floor(minx / PIXEL_SIZE_M) * PIXEL_SIZE_M
    miny = np.floor(miny / PIXEL_SIZE_M) * PIXEL_SIZE_M
    maxx = np.ceil(maxx / PIXEL_SIZE_M) * PIXEL_SIZE_M
    maxy = np.ceil(maxy / PIXEL_SIZE_M) * PIXEL_SIZE_M
    w_px = int(round((maxx - minx) / PIXEL_SIZE_M))
    h_px = int(round((maxy - miny) / PIXEL_SIZE_M))
    dst_tr = rasterio.transform.from_origin(minx, maxy, PIXEL_SIZE_M, PIXEL_SIZE_M)

    dst = np.zeros((h_px, w_px), dtype=np.uint8)
    reproject(
        source=out_img[0],
        destination=dst,
        src_transform=out_tr,
        src_crs=src_crs,
        dst_transform=dst_tr,
        dst_crs=TARGET_CRS,
        resampling=Resampling.nearest,
        src_nodata=0,
        dst_nodata=0,
    )
    inside = ~geometry_mask([geom6933], out_shape=(h_px, w_px), transform=dst_tr, invert=False)
    dst[~inside] = 0

    # Save equal-area raster for downstream resistance sensitivity & case-study mapping
    np.savez_compressed(
        OUT_CACHE / f"urtz_{patch_id}_eq6933.npz",
        raster=dst,
        origin_x=np.array([minx], dtype=np.float64),
        origin_y=np.array([maxy], dtype=np.float64),
        pixel_size=np.array([PIXEL_SIZE_M], dtype=np.float64),
    )

    graph = build_equal_area_graph(dst)
    node_level = graph["node_level"]
    node_area = graph["node_area_m2"]
    valid_node = node_area >= MIN_PATCH_AREA_M2
    n_nodes = len(node_level)
    eu = graph["edge_u"]
    ev = graph["edge_v"]

    # Pixel-level total area shares (all pixels inside URTZ, matching reference composition)
    valid_pix = dst > 0
    total_pix = int(valid_pix.sum())
    total_area_km2 = total_pix * PIXEL_AREA_M2 / 1e6

    row: dict[str, float | int | str] = {
        "Patch_ID": int(patch_id),
        "urtz_area_km2_eq6933": total_area_km2,
        "n_valid_pixels_eq6933": total_pix,
    }
    for lvl in LEVELS:
        lvl_pix = int((dst == lvl).sum())
        row[f"pct_L{lvl}"] = lvl_pix / total_pix if total_pix > 0 else 0.0
        row[f"area_km2_L{lvl}"] = lvl_pix * PIXEL_AREA_M2 / 1e6
        # True per-group retained patch counts (>= 1000 m^2)
        row[f"patches_L{lvl}"] = int(np.sum(valid_node & (node_level == lvl)))

    # Core indices & normalized area weights
    core_idx = np.flatnonzero(valid_node & (node_level == 1))
    core_areas = node_area[core_idx]
    total_core_area = float(core_areas.sum())
    core_w = core_areas / total_core_area
    # How many top L1 patches cover 99% of L1 area?
    sorted_w = np.sort(core_w)[::-1]
    cum_w = np.cumsum(sorted_w)
    row["n_L1_cover_95pct"] = int(np.searchsorted(cum_w, 0.95) + 1)
    row["n_L1_cover_99pct"] = int(np.searchsorted(cum_w, 0.99) + 1)

    # Enumerate all 16 coalitions of L2..L5 (bits 0..3 -> L2, L3, L4, L5)
    labels_by_mask: dict[int, np.ndarray] = {}
    pc_by_mask: dict[int, float] = {}
    lcc_by_mask: dict[int, float] = {}
    for m_bits in range(16):
        active = {1}
        for bit, lvl in enumerate(CANDIDATES):
            if m_bits & (1 << bit):
                active.add(lvl)
        lbl = core_components_for_coalition(
            n_nodes, node_level, valid_node, eu, ev, active, core_idx
        )
        pc, lcc, n_comp = core_pc_from_labels(lbl, core_w)
        labels_by_mask[m_bits] = lbl
        pc_by_mask[m_bits] = pc
        lcc_by_mask[m_bits] = lcc
        if m_bits == 0:
            row["CorePC_L1"] = pc
            row["CoreLCC_L1"] = lcc
            row["n_core_comp_L1"] = n_comp
        elif m_bits == 15:
            row["CorePC_L1_L5"] = pc
            row["CoreLCC_L1_L5"] = lcc

    # Cumulative sequence L1, L1+L2, L1+L2+L3, L1+L2+L3+L4, L1..L5
    row["CorePC_L1_L2"] = pc_by_mask[1]
    row["CorePC_L1_L2_L3"] = pc_by_mask[1 | 2]
    row["CorePC_L1_L2_L3_L4"] = pc_by_mask[1 | 2 | 4]

    # Exact Shapley values for L2..L5
    n = len(CANDIDATES)
    for bit, lvl in enumerate(CANDIDATES):
        phi = 0.0
        for s_mask in range(16):
            if s_mask & (1 << bit):
                continue
            s_size = int(s_mask).bit_count()
            w = factorial(s_size) * factorial(n - s_size - 1) / factorial(n)
            phi += w * (pc_by_mask[s_mask | (1 << bit)] - pc_by_mask[s_mask])
        row[f"phi_L{lvl}"] = phi

    # Single-group gains over L1 alone
    for bit, lvl in enumerate(CANDIDATES):
        row[f"gain_L{lvl}"] = pc_by_mask[1 << bit] - pc_by_mask[0]

    # Critical group by largest single-group CorePC gain (and check L1-connected threshold)
    single_gains = {f"L{lvl}": row[f"gain_L{lvl}"] for lvl in CANDIDATES}
    best_grp = max(single_gains, key=single_gains.get)
    row["top_shapley_group"] = max(
        (f"L{lvl}" for lvl in CANDIDATES), key=lambda g: row[f"phi_{g}"]
    )
    row["best_single_gain_group"] = best_grp if single_gains[best_grp] > 1e-12 else "none"

    # Symmetric lift for L2 + L4
    g2 = pc_by_mask[1] - pc_by_mask[0]
    g4 = pc_by_mask[4] - pc_by_mask[0]
    g24 = pc_by_mask[1 | 4] - pc_by_mask[0]
    better = max(g2, g4)
    row["gain_L2_L4"] = g24
    row["lift_L2_L4"] = (g24 / better - 1.0) if better > 1e-12 else np.nan

    # Exact Shapley interaction I_ij and D_ij / E_ij decomposition for L2+L4 and L2+L5
    for (li, lj) in ((2, 4), (2, 5)):
        bi = CANDIDATES.index(li)
        bj = CANDIDATES.index(lj)
        I_val = 0.0
        D_val = 0.0
        E_val = 0.0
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
            d_c = m_ij - v_c
            e_c = v_ij - v_i - v_j + m_ij
            I_val += w * (v_ij - v_i - v_j + v_c)
            D_val += w * d_c
            E_val += w * e_c
        tag = f"L{li}_L{lj}"
        row[f"I_{tag}"] = I_val
        row[f"D_{tag}"] = D_val
        row[f"E_{tag}"] = E_val
        row[f"closure_err_{tag}"] = abs(I_val - (E_val - D_val))
        row[f"dup_share_{tag}"] = D_val / (D_val + E_val) if (D_val + E_val) > 1e-12 else np.nan
        # Also store empty-background D(empty) and E(empty) for direct mapping checks
        if (li, lj) == (2, 4):
            m0 = relation_intersection_mass(labels_by_mask[1], labels_by_mask[4], core_w)
            row["D_empty_L2_L4"] = m0 - pc_by_mask[0]
            row["E_empty_L2_L4"] = pc_by_mask[5] - pc_by_mask[1] - pc_by_mask[4] + m0

    return row


def group_median_ci(values: np.ndarray, groups: np.ndarray, rng: np.random.Generator):
    df = pd.DataFrame({"v": values, "g": groups}).dropna()
    gmeans = df.groupby("g")["v"].mean().to_numpy(dtype=float)
    est = float(np.median(gmeans))
    boots = np.array(
        [np.median(rng.choice(gmeans, len(gmeans), replace=True)) for _ in range(N_BOOT)]
    )
    return est, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    t0 = time.time()
    urtz = gpd.read_file(ORIG_DATA / "spatial" / "URTZ_mapping_boundaries_405.gpkg")
    urtz_eq = urtz.to_crs(TARGET_CRS)
    raster_path = str(ORIG_DATA / "spatial" / "Land_cover_operational_levels_L1_L6.tif")

    tasks = [
        (int(urtz.Patch_ID.iloc[i]), urtz.geometry.iloc[i], urtz_eq.geometry.iloc[i])
        for i in range(len(urtz))
    ]
    rows = Parallel(n_jobs=6, backend="loky")(
        delayed(process_one_urtz)(pid, g4326, g6933, raster_path)
        for pid, g4326, g6933 in tasks
    )
    df = pd.DataFrame(rows).sort_values("Patch_ID").reset_index(drop=True)

    # Merge overlap groups & original WGS84 results for concordance check
    groups = pd.read_csv(ORIG_DATA / "results" / "core" / "overlap_groups.csv")
    df = df.merge(groups[["Patch_ID", "overlap_group"]], on="Patch_ID", how="left")

    # Derived area-efficiency metrics
    noncore_pct = df[["pct_L2", "pct_L3", "pct_L4", "pct_L5"]].sum(axis=1)
    total_phi = df[["phi_L2", "phi_L3", "phi_L4", "phi_L5"]].sum(axis=1)
    for lvl in CANDIDATES:
        df[f"area_share_nc_L{lvl}"] = df[f"pct_L{lvl}"] / noncore_pct.replace(0, np.nan)
        df[f"phi_share_L{lvl}"] = df[f"phi_L{lvl}"] / total_phi.replace(0, np.nan)
        df[f"phi_area_ratio_L{lvl}"] = df[f"phi_share_L{lvl}"] / df[f"area_share_nc_L{lvl}"].replace(0, np.nan)

    df.to_csv(OUT_RES / "equal_area_urtz_summary.csv", index=False)

    # Build EPSG:6933 land-cover composition and Shapley summary table
    labels = {
        1: "L1 Reference core (forest/wetland)",
        2: "L2 Shrub–grass",
        3: "L3 Water",
        4: "L4 Cropland",
        5: "L5 Sparse/bare",
        6: "L6 Built-up",
    }
    t1_rows = []
    for lvl in LEVELS:
        pct = df[f"pct_L{lvl}"] * 100.0
        pat = df[f"patches_L{lvl}"]
        rec = {
            "Group": labels[lvl],
            "Area share (%)": f"{pct.median():.1f} ({pct.quantile(0.25):.1f}–{pct.quantile(0.75):.1f})",
            "Patches (median, IQR)": f"{pat.median():.0f} ({pat.quantile(0.25):.0f}–{pat.quantile(0.75):.0f})",
            "Total patches (405 URTZs)": f"{int(pat.sum()):,}",
        }
        if lvl in CANDIDATES:
            phi = df[f"phi_L{lvl}"]
            nd = 4 if lvl in (3, 5) else 3
            rec["Shapley contribution"] = (
                f"{phi.median():.{nd}f} ({phi.quantile(0.25):.{nd}f}–{phi.quantile(0.75):.{nd}f})"
            )
            rec["Contribution / area ratio"] = f"{df[f'phi_area_ratio_L{lvl}'].median():.2f}"
            rec["Largest contributor (%)"] = f"{(df['top_shapley_group'] == f'L{lvl}').mean() * 100:.1f}"
        else:
            rec["Shapley contribution"] = "—"
            rec["Contribution / area ratio"] = "—"
            rec["Largest contributor (%)"] = "—"
        t1_rows.append(rec)

    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(OUT_RES / "Table1_fixed_equal_area.csv", index=False)
    (OUT_RES / "Table1_fixed_equal_area.md").write_text(t1_df.to_markdown(index=False), encoding="utf-8")

    # Concordance against original EPSG:4326 revision table
    orig = pd.read_csv(REV_RES / "urtz_revision_table.csv")
    m = df.merge(orig, on="Patch_ID", suffixes=("_eq", "_wgs"))
    rng = np.random.default_rng(SEED)
    d_grp_est, d_lo, d_hi = group_median_ci(df["D_L2_L4"].to_numpy(), df["overlap_group"].to_numpy(), rng)
    e_grp_est, e_lo, e_hi = group_median_ci(df["E_L2_L4"].to_numpy(), df["overlap_group"].to_numpy(), rng)
    dup_grp_ratio = d_grp_est / (d_grp_est + e_grp_est) * 100.0

    concordance = [
        ("phi_L2 median", m["phi_L2_wgs"].median(), m["phi_L2_eq"].median(),
         stats.spearmanr(m["phi_L2_wgs"], m["phi_L2_eq"]).statistic),
        ("phi_L4 median", m["phi_L4_wgs"].median(), m["phi_L4_eq"].median(),
         stats.spearmanr(m["phi_L4_wgs"], m["phi_L4_eq"]).statistic),
        ("phi_L3 median", m["phi_L3_wgs"].median(), m["phi_L3_eq"].median(),
         stats.spearmanr(m["phi_L3_wgs"], m["phi_L3_eq"]).statistic),
        ("phi_L5 median", m["phi_L5_wgs"].median(), m["phi_L5_eq"].median(),
         stats.spearmanr(m["phi_L5_wgs"], m["phi_L5_eq"]).statistic),
        ("Lift L2+L4 median (%)", m["lift"].median() * 100, m["lift_L2_L4"].median() * 100,
         stats.spearmanr(m["lift"].dropna(), m.loc[m["lift"].notna(), "lift_L2_L4"]).statistic),
        ("Lift < 10% share (%)", (m["lift"] < 0.10).mean() * 100, (m["lift_L2_L4"] < 0.10).mean() * 100, np.nan),
        ("Lift < 25% share (%)", (m["lift"] < 0.25).mean() * 100, (m["lift_L2_L4"] < 0.25).mean() * 100, np.nan),
        ("Duplicate share URTZ median (%)", m["observed_duplicate_share"].median() * 100,
         m["dup_share_L2_L4"].median() * 100,
         stats.spearmanr(m["observed_duplicate_share"].dropna(), m.loc[m["observed_duplicate_share"].notna(), "dup_share_L2_L4"]).statistic),
        ("Duplicate share group-level (%)", 99.5, dup_grp_ratio, np.nan),
        ("Top contributor agreement (%)", 100.0,
         ((m[["phi_L2_wgs", "phi_L3_wgs", "phi_L4_wgs", "phi_L5_wgs"]].idxmax(axis=1).str.replace("phi_", "").str.replace("_wgs", ""))
          == m["top_shapley_group"]).mean() * 100, np.nan),
        ("Max numerical closure |I-(E-D)|", np.nan, float(df["closure_err_L2_L4"].max()), np.nan),
    ]
    conc_df = pd.DataFrame(concordance, columns=["Metric", "Original_EPSG4326", "EqualArea_EPSG6933", "Spearman_rho"])
    conc_df.to_csv(OUT_RES / "equal_area_vs_wgs84_concordance.csv", index=False)

    print(f"Completed all 405 URTZs in EPSG:6933 in {time.time() - t0:.1f}s")
    print("\n=== Summary Table (EPSG:6933) ===")
    print(t1_df.to_string(index=False))
    print("\n=== CONCORDANCE: EPSG:4326 vs EPSG:6933 ===")
    print(conc_df.to_string(index=False))
    print("\n=== L1 PATCH CONCENTRATION (for resistance benchmark) ===")
    print("Median n_L1_cover_95pct:", df["n_L1_cover_95pct"].median(),
          "p90:", df["n_L1_cover_95pct"].quantile(0.90))
    print("Median n_L1_cover_99pct:", df["n_L1_cover_99pct"].median(),
          "p90:", df["n_L1_cover_99pct"].quantile(0.90))
    print(f"Group-median D={d_grp_est:.5f} (CI {d_lo:.5f}-{d_hi:.5f}), "
          f"E={e_grp_est:.6f} (CI {e_lo:.6f}-{e_hi:.6f}), dup_share={dup_grp_ratio:.2f}%")


if __name__ == "__main__":
    main()
