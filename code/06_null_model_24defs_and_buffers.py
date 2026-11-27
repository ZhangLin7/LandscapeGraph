"""Run 499-replicate area-matched null permutations, 24 graph definitions,
order-free spatial typology, and 6-12 km fixed-buffer sensitivity in EPSG:6933."""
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
OUT_ROOT = ROOT
OUT_RES = OUT_ROOT / "results"
CACHE_EQ = OUT_ROOT / "cache_eq6933"
OUT_RES.mkdir(parents=True, exist_ok=True)

TARGET_CRS = "EPSG:6933"
PIXEL_SIZE_M = 30.0
PIXEL_AREA_M2 = 900.0
LEVELS = (1, 2, 3, 4, 5, 6)
CANDIDATES = (2, 3, 4, 5)
PAIRS = ((2, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 5))
PAIR_NAMES = tuple(f"L{a}+L{b}" for a, b in PAIRS)
ADJ_RULES = ("queen", "rook")
MIN_AREAS = (0.0, 1000.0, 5000.0, 10000.0)
MIN_CONTACTS = (1, 3, 5)
BASELINE_SETTING = "queen_a1000_c1"

N_NULL = 499
AREA_BINS_PER_OCTAVE = 8
MAX_AREA_DEV = 0.02
N_BOOT = 2000
SEED = 20261126

# Precompute Shapley & Grabisch-Roubens weights for n = 4
N_CAND = 4
SHAPLEY_W = np.zeros((N_CAND, 16), dtype=np.float64)
for _bi in range(N_CAND):
    for _m in range(16):
        if not (_m & (1 << _bi)):
            _s = int(_m).bit_count()
            SHAPLEY_W[_bi, _m] = factorial(_s) * factorial(N_CAND - _s - 1) / factorial(N_CAND)

INTER_W = []
for _pi, (_li, _lj) in enumerate(PAIRS):
    _bi = CANDIDATES.index(_li)
    _bj = CANDIDATES.index(_lj)
    _terms = []
    for _cm in range(16):
        if not (_cm & (1 << _bi)) and not (_cm & (1 << _bj)):
            _cs = int(_cm).bit_count()
            _w = factorial(_cs) * factorial(N_CAND - _cs - 2) / factorial(N_CAND - 1)
            _terms.append((_cm, _cm | (1 << _bi), _cm | (1 << _bj), _cm | (1 << _bi) | (1 << _bj), _w))
    INTER_W.append(_terms)


def contact_codes(node_map: np.ndarray, shifts: tuple[tuple[int, int], ...], base: int):
    parts = []
    h, w = node_map.shape
    for dr, dc in shifts:
        r0 = slice(0, h - dr) if dr >= 0 else slice(-dr, h)
        r1 = slice(dr, h) if dr >= 0 else slice(0, h + dr)
        c0 = slice(0, w - dc) if dc >= 0 else slice(-dc, w)
        c1 = slice(dc, w) if dc >= 0 else slice(0, w + dc)
        a = node_map[r0, c0]
        b = node_map[r1, c1]
        ok = (a > 0) & (b > 0) & (a != b)
        if not np.any(ok):
            continue
        av = a[ok].astype(np.int64, copy=False)
        bv = b[ok].astype(np.int64, copy=False)
        parts.append(np.minimum(av, bv) * base + np.maximum(av, bv))
    if not parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts), return_counts=True)


def build_graph_from_raster(arr: np.ndarray):
    struct = np.ones((3, 3), dtype=np.uint8)
    node_map = np.zeros(arr.shape, dtype=np.int32)
    lvls, pixs = [], []
    nid = 1
    for lvl in LEVELS:
        lbl, nc = ndimage.label(arr == lvl, structure=struct)
        if nc == 0:
            continue
        cnt = np.bincount(lbl.ravel())[1:].astype(np.int64)
        lut = np.zeros(nc + 1, dtype=np.int32)
        lut[1:] = np.arange(nid, nid + nc, dtype=np.int32)
        m = lbl > 0
        node_map[m] = lut[lbl[m]]
        lvls.append(np.full(nc, lvl, dtype=np.uint8))
        pixs.append(cnt)
        nid += nc
    if not lvls:
        return None
    node_level = np.concatenate(lvls)
    node_pix = np.concatenate(pixs)
    node_area = node_pix.astype(np.float64) * PIXEL_AREA_M2
    base = len(node_level) + 1
    cc, cn = contact_codes(node_map, ((0, 1), (1, 0)), base)
    dc, dn = contact_codes(node_map, ((1, 1), (1, -1)), base)
    ac = np.union1d(cc, dc)
    ca = np.zeros(len(ac), dtype=np.int64)
    da = np.zeros(len(ac), dtype=np.int64)
    if len(cc):
        ca[np.searchsorted(ac, cc)] = cn
    if len(dc):
        da[np.searchsorted(ac, dc)] = dn
    return {
        "level": node_level,
        "pix": node_pix,
        "area": node_area,
        "eu": (ac // base - 1).astype(np.int32),
        "ev": (ac % base - 1).astype(np.int32),
        "card": ca,
        "diag": da,
    }


def eval_coalitions_fast(
    level: np.ndarray,
    core_idx: np.ndarray,
    core_w: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    n_nodes: int,
    need_de: bool = True,
):
    """Evaluate all 16 coalitions of L2..L5 on a compacted graph (levels 1..5).
    Returns (pc_16, lcc_16, phi_pc_4, phi_lcc_4, inter_pc_6, inter_lcc_6, D_6, E_6)."""
    node_bit = np.zeros(n_nodes, dtype=np.uint8)
    noncore = level >= 2
    node_bit[noncore] = np.left_shift(1, level[noncore] - 2).astype(np.uint8)
    core_mask = level == 1

    pc = np.empty(16, dtype=np.float64)
    lcc = np.empty(16, dtype=np.float64)
    core_lbls = [None] * 16 if need_de else None

    for m_bits in range(16):
        inc = core_mask | ((node_bit & m_bits) != 0)
        em = inc[eu] & inc[ev]
        u = eu[em]
        v = ev[em]
        if len(u):
            adj = sparse.csr_matrix(
                (np.ones(len(u), dtype=np.int8), (u, v)),
                shape=(n_nodes, n_nodes),
            )
            _, lbl = connected_components(adj, directed=False)
            cl = lbl[core_idx]
        else:
            cl = np.arange(len(core_idx), dtype=np.int32)
        _, inv = np.unique(cl, return_inverse=True)
        cw = np.bincount(inv, weights=core_w)
        pc[m_bits] = float(np.sum(cw * cw))
        lcc[m_bits] = float(cw.max())
        if need_de:
            core_lbls[m_bits] = inv.astype(np.int32)

    phi_pc = np.zeros(4, dtype=np.float64)
    phi_lcc = np.zeros(4, dtype=np.float64)
    for bi in range(4):
        bit = 1 << bi
        for m_bits in range(16):
            if not (m_bits & bit):
                w = SHAPLEY_W[bi, m_bits]
                phi_pc[bi] += w * (pc[m_bits | bit] - pc[m_bits])
                phi_lcc[bi] += w * (lcc[m_bits | bit] - lcc[m_bits])

    inter_pc = np.zeros(6, dtype=np.float64)
    inter_lcc = np.zeros(6, dtype=np.float64)
    D_arr = np.zeros(6, dtype=np.float64)
    E_arr = np.zeros(6, dtype=np.float64)
    for pi, terms in enumerate(INTER_W):
        for cm, mi, mj, mij, w in terms:
            inter_pc[pi] += w * (pc[mij] - pc[mi] - pc[mj] + pc[cm])
            inter_lcc[pi] += w * (lcc[mij] - lcc[mi] - lcc[mj] + lcc[cm])
            if need_de:
                la = core_lbls[mi]
                lb = core_lbls[mj]
                base = int(lb.max()) + 1
                joint = la.astype(np.int64) * base + lb.astype(np.int64)
                _, inv_j = np.unique(joint, return_inverse=True)
                cw_j = np.bincount(inv_j, weights=core_w)
                m_mass = float(np.sum(cw_j * cw_j))
                D_arr[pi] += w * (m_mass - pc[cm])
                E_arr[pi] += w * (pc[mij] - pc[mi] - pc[mj] + m_mass)

    return pc, lcc, phi_pc, phi_lcc, inter_pc, inter_lcc, D_arr, E_arr


def compact_graph_for_setting(g: dict, adj: str, min_area: float, min_c: int):
    contacts = g["card"] if adj == "rook" else (g["card"] + g["diag"])
    keep = (g["area"] >= min_area) & (g["level"] <= 5)
    idx = np.flatnonzero(keep)
    remap = np.full(len(g["level"]), -1, dtype=np.int32)
    remap[idx] = np.arange(len(idx), dtype=np.int32)
    em = keep[g["eu"]] & keep[g["ev"]] & (contacts >= min_c)
    lvl = g["level"][idx]
    area = g["area"][idx]
    pix = g["pix"][idx]
    eu = remap[g["eu"][em]]
    ev = remap[g["ev"][em]]
    core_idx = np.flatnonzero(lvl == 1)
    core_w = area[core_idx] / float(area[core_idx].sum())
    return lvl, area, pix, core_idx, core_w, eu, ev, len(idx)


def area_strata(pix: np.ndarray, lvl: np.ndarray) -> list[np.ndarray]:
    elig = np.flatnonzero((lvl >= 2) & (lvl <= 5))
    strata = np.floor(np.log2(pix[elig]) * AREA_BINS_PER_OCTAVE).astype(np.int32)
    groups = []
    for st in np.unique(strata):
        mem = elig[strata == st]
        if len(mem) > 1 and len(np.unique(lvl[mem])) > 1:
            groups.append(mem)
    return groups


def permute_labels(obs_lvl: np.ndarray, area: np.ndarray, groups: list[np.ndarray], obs_cls_area: np.ndarray, rng):
    noncore = (obs_lvl >= 2) & (obs_lvl <= 5)
    denom = np.where(obs_cls_area > 0, obs_cls_area, 1.0)
    for _ in range(10000):
        cand = obs_lvl.copy()
        for mem in groups:
            cand[mem] = rng.permutation(obs_lvl[mem])
        ca = np.bincount(cand, weights=area, minlength=6)[2:6]
        dev = np.abs(ca - obs_cls_area) / denom
        dev[obs_cls_area == 0] = 0.0
        if dev.max(initial=0.0) <= MAX_AREA_DEV:
            return cand, float(np.mean(cand[noncore] != obs_lvl[noncore]))
    raise RuntimeError("Area-matched permutation failed in 10,000 attempts")


def run_urtz_24def_and_null(patch_id: int) -> dict:
    arr = np.load(CACHE_EQ / f"urtz_{patch_id}_eq6933.npz")["raster"]
    g = build_graph_from_raster(arr)

    # Part A: All 24 graph definitions
    def_records = []
    base_pack = None
    for adj in ADJ_RULES:
        for ma in MIN_AREAS:
            for mc in MIN_CONTACTS:
                sid = f"{adj}_a{int(ma)}_c{mc}"
                lvl, area, pix, c_idx, c_w, eu, ev, n_n = compact_graph_for_setting(g, adj, ma, mc)
                pc, lcc, phi_pc, phi_lcc, i_pc, i_lcc, d_arr, e_arr = eval_coalitions_fast(
                    lvl, c_idx, c_w, eu, ev, n_n, need_de=True
                )
                rec = {
                    "Patch_ID": patch_id,
                    "setting": sid,
                    "adjacency": adj,
                    "min_area": ma,
                    "min_contact": mc,
                    "CorePC_L1": pc[0],
                    "CoreLCC_L1": lcc[0],
                    "phi_pc_L2": phi_pc[0],
                    "phi_pc_L3": phi_pc[1],
                    "phi_pc_L4": phi_pc[2],
                    "phi_pc_L5": phi_pc[3],
                    "phi_lcc_L2": phi_lcc[0],
                    "phi_lcc_L3": phi_lcc[1],
                    "phi_lcc_L4": phi_lcc[2],
                    "phi_lcc_L5": phi_lcc[3],
                    "top_pc": f"L{CANDIDATES[int(np.argmax(phi_pc))]}",
                }
                for pi, pname in enumerate(PAIR_NAMES):
                    rec[f"I_pc_{pname}"] = i_pc[pi]
                    rec[f"I_lcc_{pname}"] = i_lcc[pi]
                    rec[f"D_{pname}"] = d_arr[pi]
                    rec[f"E_{pname}"] = e_arr[pi]
                def_records.append(rec)
                if sid == BASELINE_SETTING:
                    base_pack = (lvl, area, pix, c_idx, c_w, eu, ev, n_n, pc, lcc, phi_pc, phi_lcc, i_pc, i_lcc, d_arr, e_arr)

    # Part B: 499 Area-matched label-permutation null model on EPSG:6933 baseline
    lvl, area, pix, c_idx, c_w, eu, ev, n_n, obs_pc, obs_lcc, obs_phi_pc, obs_phi_lcc, obs_i_pc, obs_i_lcc, obs_d, obs_e = base_pack
    groups = area_strata(pix, lvl)
    obs_cls_area = np.bincount(lvl, weights=area, minlength=6)[2:6]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, patch_id]))

    null_phi_pc = np.empty((N_NULL, 4), dtype=np.float64)
    null_phi_lcc = np.empty((N_NULL, 4), dtype=np.float64)
    null_i_pc = np.empty((N_NULL, 6), dtype=np.float64)
    null_i_lcc = np.empty((N_NULL, 6), dtype=np.float64)
    null_d = np.empty((N_NULL, 6), dtype=np.float64)
    null_e = np.empty((N_NULL, 6), dtype=np.float64)
    changed = np.empty(N_NULL, dtype=np.float64)

    for rep in range(N_NULL):
        cand_lvl, ch = permute_labels(lvl, area, groups, obs_cls_area, rng)
        _, _, n_phi_pc, n_phi_lcc, n_i_pc, n_i_lcc, n_d, n_e = eval_coalitions_fast(
            cand_lvl, c_idx, c_w, eu, ev, n_n, need_de=True
        )
        null_phi_pc[rep] = n_phi_pc
        null_phi_lcc[rep] = n_phi_lcc
        null_i_pc[rep] = n_i_pc
        null_i_lcc[rep] = n_i_lcc
        null_d[rep] = n_d
        null_e[rep] = n_e
        changed[rep] = ch

    # Summarize patch-level observed vs null means (for group-bootstrap + exact MC p-values)
    # Also compute exact order-free typology metrics
    g2 = obs_pc[1] - obs_pc[0]
    g3 = obs_pc[2] - obs_pc[0]
    g4 = obs_pc[4] - obs_pc[0]
    g5 = obs_pc[8] - obs_pc[0]
    g24 = obs_pc[5] - obs_pc[0]
    better24 = max(g2, g4)
    lift24 = (g24 / better24 - 1.0) if better24 > 1e-12 else np.nan
    best_single = max((("L2", g2), ("L3", g3), ("L4", g4), ("L5", g5)), key=lambda x: x[1])

    # Order-free typology:
    # 1) Core-intact / maintenance: CoreLCC_L1 >= 0.90 or max single gain < 0.08
    # 2) Water-critical (riparian): L3 has largest single-group CorePC gain >= 0.08
    # 3) Complementary L2+L4: fragmented & L2/L4 dominant & lift >= 25%
    # 4) Moderate-complementarity L2+L4: lift in [10%, 25%)
    # 5) Redundant L2-L4 substitution hotspot: lift < 10% (split L2-led vs L4-led)
    if obs_lcc[0] >= 0.90 or best_single[1] < 0.08:
        of_type = "Core-intact / maintenance"
    elif best_single[0] == "L3":
        of_type = "Water-critical (riparian)"
    elif best_single[0] == "L5":
        of_type = "Sparse/bare-led"
    elif not np.isnan(lift24) and lift24 >= 0.25:
        of_type = "Complementary L2+L4 (lift >=25%)"
    elif not np.isnan(lift24) and lift24 >= 0.10:
        of_type = "Partial complementarity (10-25%)"
    else:
        of_type = "Redundant substitution (lift <10%)"

    null_summary = {
        "Patch_ID": patch_id,
        "changed_node_share_median": float(np.median(changed)),
        "CorePC_L1": obs_pc[0],
        "CoreLCC_L1": obs_lcc[0],
        "gain_L2": g2,
        "gain_L3": g3,
        "gain_L4": g4,
        "gain_L5": g5,
        "gain_L2_L4": g24,
        "lift_L2_L4": lift24,
        "best_single_group": best_single[0],
        "best_single_gain": best_single[1],
        "order_free_typology": of_type,
        "obs_phi_pc": obs_phi_pc,
        "null_phi_pc": null_phi_pc,
        "obs_phi_lcc": obs_phi_lcc,
        "null_phi_lcc": null_phi_lcc,
        "obs_i_pc": obs_i_pc,
        "null_i_pc": null_i_pc,
        "obs_i_lcc": obs_i_lcc,
        "null_i_lcc": null_i_lcc,
        "obs_d": obs_d,
        "null_d": null_d,
        "obs_e": obs_e,
        "null_e": null_e,
    }
    return {"defs": def_records, "null": null_summary}


def run_urtz_windows_eq6933(patch_id: int, urban_geom6933, raster_path: str) -> list[dict]:
    """Compute 6, 9, and 12 km equal-area EPSG:6933 fixed-radius windows."""
    out = []
    with rasterio.open(raster_path) as src:
        src_crs = src.crs
        for r_km in (6, 9, 12):
            buf6933 = urban_geom6933.buffer(r_km * 1000.0)
            buf4326 = gpd.GeoSeries([buf6933], crs=TARGET_CRS).to_crs("EPSG:4326").iloc[0]
            clipped, c_tr = mask(src, [buf4326.buffer(0.002)], crop=True, filled=True, nodata=0)

            minx, miny, maxx, maxy = buf6933.bounds
            minx = np.floor(minx / PIXEL_SIZE_M) * PIXEL_SIZE_M
            miny = np.floor(miny / PIXEL_SIZE_M) * PIXEL_SIZE_M
            maxx = np.ceil(maxx / PIXEL_SIZE_M) * PIXEL_SIZE_M
            maxy = np.ceil(maxy / PIXEL_SIZE_M) * PIXEL_SIZE_M
            w_px = int(round((maxx - minx) / PIXEL_SIZE_M))
            h_px = int(round((maxy - miny) / PIXEL_SIZE_M))
            dst_tr = rasterio.transform.from_origin(minx, maxy, PIXEL_SIZE_M, PIXEL_SIZE_M)

            dst = np.zeros((h_px, w_px), dtype=np.uint8)
            reproject(
                source=clipped[0],
                destination=dst,
                src_transform=c_tr,
                src_crs=src_crs,
                dst_transform=dst_tr,
                dst_crs=TARGET_CRS,
                resampling=Resampling.nearest,
                src_nodata=0,
                dst_nodata=0,
            )
            inside = ~geometry_mask([buf6933], out_shape=(h_px, w_px), transform=dst_tr, invert=False)
            dst[~inside] = 0
            g = build_graph_from_raster(dst)
            if g is None or not np.any((g["level"] == 1) & (g["area"] >= 1000.0)):
                continue
            lvl, area, pix, c_idx, c_w, eu, ev, n_n = compact_graph_for_setting(g, "queen", 1000.0, 1)
            pc, _, phi_pc, _, i_pc, _, d_arr, e_arr = eval_coalitions_fast(
                lvl, c_idx, c_w, eu, ev, n_n, need_de=True
            )
            g2 = pc[1] - pc[0]
            g4 = pc[4] - pc[0]
            g24 = pc[5] - pc[0]
            better = max(g2, g4)
            lift = (g24 / better - 1.0) if better > 1e-12 else np.nan
            d24, e24 = d_arr[1], e_arr[1]
            out.append({
                "Patch_ID": patch_id,
                "radius_km": r_km,
                "phi_L2": phi_pc[0],
                "phi_L3": phi_pc[1],
                "phi_L4": phi_pc[2],
                "phi_L5": phi_pc[3],
                "top_group": f"L{CANDIDATES[int(np.argmax(phi_pc))]}",
                "lift_L2_L4": lift,
                "D_L2_L4": d24,
                "E_L2_L4": e24,
                "dup_share_L2_L4": d24 / (d24 + e24) if (d24 + e24) > 1e-12 else np.nan,
            })
    return out


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty_like(adj)
    res[order] = np.minimum(adj, 1.0)
    return res


def group_med(vals: np.ndarray, grp: np.ndarray) -> float:
    df = pd.DataFrame({"v": vals, "g": grp}).dropna()
    return float(df.groupby("g")["v"].mean().median())


def group_boot_ci(vals: np.ndarray, grp: np.ndarray, seed_off: int) -> tuple[float, float, float]:
    df = pd.DataFrame({"v": vals, "g": grp}).dropna()
    gm = df.groupby("g")["v"].mean().to_numpy(dtype=float)
    est = float(np.median(gm))
    rng = np.random.default_rng(SEED + seed_off)
    boots = np.array([np.median(rng.choice(gm, len(gm), replace=True)) for _ in range(N_BOOT)])
    return est, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    t0 = time.time()
    eq = pd.read_csv(OUT_RES / "equal_area_urtz_summary.csv").sort_values("Patch_ID").reset_index(drop=True)
    pids = eq["Patch_ID"].astype(int).tolist()
    grp = eq["overlap_group"].to_numpy()

    print("Step 1/2: Running 24 graph definitions + 499 area-matched null replicates in EPSG:6933 (405 URTZs)...")
    res_list = Parallel(n_jobs=6, backend="loky")(
        delayed(run_urtz_24def_and_null)(pid) for pid in pids
    )
    t1 = time.time()
    print(f"Finished 24-def + 499-null across 405 URTZs in {t1 - t0:.1f}s")

    # --- Aggregate 24-definition stability ---
    def_df = pd.DataFrame([r for item in res_list for r in item["defs"]])
    def_df.to_csv(OUT_RES / "eq6933_24defs_per_urtz.csv", index=False)

    base_def = def_df[def_df["setting"] == BASELINE_SETTING].sort_values("Patch_ID").reset_index(drop=True)
    base_vec = base_def[["phi_pc_L2", "phi_pc_L3", "phi_pc_L4", "phi_pc_L5"]].to_numpy().ravel()
    stab_rows = []
    for sid, sub in def_df.groupby("setting", sort=True):
        sub = sub.sort_values("Patch_ID").reset_index(drop=True)
        vec = sub[["phi_pc_L2", "phi_pc_L3", "phi_pc_L4", "phi_pc_L5"]].to_numpy().ravel()
        rho = float(stats.spearmanr(base_vec, vec).statistic)
        top_agree = float((sub["top_pc"] == base_def["top_pc"]).mean())
        l24_first = float(sub["top_pc"].isin(["L2", "L4"]).mean())
        i24_med = float(sub["I_pc_L2+L4"].median())
        d24_med = float(sub["D_L2+L4"].median())
        e24_med = float(sub["E_L2+L4"].median())
        stab_rows.append({
            "setting": sid,
            "adjacency": sub["adjacency"].iloc[0],
            "min_area": sub["min_area"].iloc[0],
            "min_contact": sub["min_contact"].iloc[0],
            "rank_rho_vs_baseline": rho,
            "top_agreement_vs_baseline": top_agree,
            "L2_or_L4_first_share": l24_first,
            "I_L2_L4_median": i24_med,
            "D_L2_L4_median": d24_med,
            "E_L2_L4_median": e24_med,
            "dup_share_L2_L4": d24_med / (d24_med + e24_med) if (d24_med + e24_med) > 0 else np.nan,
        })
    stab_df = pd.DataFrame(stab_rows)
    stab_df.to_csv(OUT_RES / "eq6933_24defs_stability.csv", index=False)

    # --- Aggregate 499-replicate matched-null inference (exact overlap-group statistics) ---
    nulls = [item["null"] for item in res_list]
    typ_df = pd.DataFrame([{k: v for k, v in n.items() if not isinstance(v, np.ndarray)} for n in nulls])
    typ_df["overlap_group"] = grp
    typ_df.to_csv(OUT_RES / "eq6933_order_free_typology.csv", index=False)

    # Stack arrays: (405, 4) and (405, 499, 4), etc.
    obs_phi_pc = np.stack([n["obs_phi_pc"] for n in nulls])       # (405, 4)
    null_phi_pc = np.stack([n["null_phi_pc"] for n in nulls])     # (405, 499, 4)
    obs_phi_lcc = np.stack([n["obs_phi_lcc"] for n in nulls])
    null_phi_lcc = np.stack([n["null_phi_lcc"] for n in nulls])
    obs_i_pc = np.stack([n["obs_i_pc"] for n in nulls])           # (405, 6)
    null_i_pc = np.stack([n["null_i_pc"] for n in nulls])         # (405, 499, 6)
    obs_d = np.stack([n["obs_d"] for n in nulls])
    null_d = np.stack([n["null_d"] for n in nulls])
    obs_e = np.stack([n["obs_e"] for n in nulls])
    null_e = np.stack([n["null_e"] for n in nulls])

    # Precompute group indices for fast group-level null distributions
    uniq_g = np.unique(grp)
    g_masks = [grp == g for g in uniq_g]

    def grp_median_matrix(mat_405_rep: np.ndarray) -> np.ndarray:
        """Return (rep,) array of median-of-group-means."""
        gm = np.stack([mat_405_rep[m].mean(axis=0) for m in g_masks], axis=0)  # (114, rep)
        return np.median(gm, axis=0)

    # 1) Contribution matched-null family (8 tests: 4 groups x 2 endpoints)
    c_rows = []
    for metric_name, obs_m, null_m in (("CorePC", obs_phi_pc, null_phi_pc), ("CoreLCC", obs_phi_lcc, null_phi_lcc)):
        for bi, lvl in enumerate(CANDIDATES):
            o_stat = group_med(obs_m[:, bi], grp)
            n_dist = grp_median_matrix(null_m[:, :, bi])
            # Upper-tail test for positive configuration advantage
            p_val = float((np.sum(n_dist >= o_stat) + 1) / (N_NULL + 1))
            diff_patch = obs_m[:, bi] - null_m[:, :, bi].mean(axis=1)
            eff, ci_lo, ci_hi = group_boot_ci(diff_patch, grp, seed_off=100 + bi + (0 if metric_name == "CorePC" else 10))
            c_rows.append({
                "metric": metric_name,
                "group": f"L{lvl}",
                "obs_group_median": o_stat,
                "null_group_median": float(np.median(n_dist)),
                "null_95_lo": float(np.quantile(n_dist, 0.025)),
                "null_95_hi": float(np.quantile(n_dist, 0.975)),
                "null_adj_effect": eff,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "p_upper": p_val,
            })
    c_df = pd.DataFrame(c_rows)
    c_df["q_fdr"] = bh_fdr(c_df["p_upper"].to_numpy())
    c_df.to_csv(OUT_RES / "eq6933_null_contributions.csv", index=False)

    # 2) Pairwise interaction matched-null family (6 pairs, CorePC)
    i_rows = []
    for pi, pname in enumerate(PAIR_NAMES):
        o_stat = group_med(obs_i_pc[:, pi], grp)
        n_dist = grp_median_matrix(null_i_pc[:, :, pi])
        n_med = float(np.median(n_dist))
        # Two-sided MC test around null median
        p_val = float((np.sum(np.abs(n_dist - n_med) >= abs(o_stat - n_med)) + 1) / (N_NULL + 1))
        diff_patch = obs_i_pc[:, pi] - null_i_pc[:, :, pi].mean(axis=1)
        eff, ci_lo, ci_hi = group_boot_ci(diff_patch, grp, seed_off=200 + pi)
        # Cross-definition sign consistency (out of 24)
        col_i = f"I_pc_{pname}"
        def_meds = def_df.groupby("setting")[col_i].median()
        obs_sign = np.sign(o_stat) if abs(o_stat) > 1e-12 else 0
        sign_cons = int(np.sum(np.sign(def_meds) == obs_sign)) if obs_sign != 0 else 0
        i_rows.append({
            "pair": pname,
            "obs_group_median": o_stat,
            "null_group_median": n_med,
            "null_adj_effect": eff,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "p_two_sided": p_val,
            "sign_consistency_24": sign_cons,
        })
    i_df = pd.DataFrame(i_rows)
    i_df["q_fdr"] = bh_fdr(i_df["p_two_sided"].to_numpy())
    i_df.to_csv(OUT_RES / "eq6933_null_interactions.csv", index=False)

    # 3) D & E matched-null decomposition (focal pairs L2+L4 and L2+L5 -> 4-test primary family)
    de_rows = []
    for pi, pname in enumerate(PAIR_NAMES):
        od = group_med(obs_d[:, pi], grp)
        oe = group_med(obs_e[:, pi], grp)
        nd_dist = grp_median_matrix(null_d[:, :, pi])
        ne_dist = grp_median_matrix(null_e[:, :, pi])
        p_d_excess = float((np.sum(nd_dist >= od) + 1) / (N_NULL + 1))
        p_e_deficit = float((np.sum(ne_dist <= oe) + 1) / (N_NULL + 1))
        d_eff, d_lo, d_hi = group_boot_ci(obs_d[:, pi] - null_d[:, :, pi].mean(axis=1), grp, seed_off=300 + pi)
        e_def, e_lo, e_hi = group_boot_ci(null_e[:, :, pi].mean(axis=1) - obs_e[:, pi], grp, seed_off=400 + pi)
        de_rows.append({
            "pair": pname,
            "D_group_median": od,
            "E_group_median": oe,
            "dup_share_group_pct": od / (od + oe) * 100.0 if (od + oe) > 0 else np.nan,
            "D_excess_eff": d_eff,
            "D_excess_ci_lo": d_lo,
            "D_excess_ci_hi": d_hi,
            "p_D_excess": p_d_excess,
            "E_deficit_eff": e_def,
            "E_deficit_ci_lo": e_lo,
            "E_deficit_ci_hi": e_hi,
            "p_E_deficit": p_e_deficit,
        })
    de_df = pd.DataFrame(de_rows)
    # Apply BH-FDR to the 4-test focal family (L2+L4, L2+L5 x D-excess, E-deficit)
    focal_idx = de_df["pair"].isin(["L2+L4", "L2+L5"])
    p4 = np.concatenate([de_df.loc[focal_idx, "p_D_excess"].to_numpy(), de_df.loc[focal_idx, "p_E_deficit"].to_numpy()])
    q4 = bh_fdr(p4)
    de_df["q_D_excess_focal"] = np.nan
    de_df["q_E_deficit_focal"] = np.nan
    de_df.loc[focal_idx, "q_D_excess_focal"] = q4[:2]
    de_df.loc[focal_idx, "q_E_deficit_focal"] = q4[2:]
    de_df.to_csv(OUT_RES / "eq6933_null_DE_decomposition.csv", index=False)

    # --- Step 2/2: Equal-area EPSG:6933 6/9/12 km windows across all 405 URTZs ---
    print("Step 2/2: Running 6, 9, and 12 km equal-area EPSG:6933 fixed windows (405 URTZs)...")
    t2 = time.time()
    urban = gpd.read_file(ORIG_DATA / "spatial" / "Urban_mapping_boundaries_valid_405.gpkg").to_crs(TARGET_CRS)
    urban["Patch_ID"] = urban["Patch_ID"].astype(int)
    u_geom = dict(zip(urban["Patch_ID"], urban.geometry))
    raster_path = str(ORIG_DATA / "spatial" / "Land_cover_operational_levels_L1_L6.tif")

    win_nested = Parallel(n_jobs=6, backend="loky")(
        delayed(run_urtz_windows_eq6933)(pid, u_geom[pid], raster_path) for pid in pids
    )
    win_df = pd.DataFrame([r for sub in win_nested for r in sub])
    win_df.to_csv(OUT_RES / "eq6933_windows_6_9_12km_per_urtz.csv", index=False)

    # Summarize window sensitivity vs EPSG:6933 baseline
    base_sh = eq.set_index("Patch_ID")[["phi_L2", "phi_L3", "phi_L4", "phi_L5", "top_shapley_group"]]
    win_sum_rows = []
    for r_km, sub in win_df.groupby("radius_km", sort=True):
        m = sub.merge(base_sh, left_on="Patch_ID", right_index=True, suffixes=("_w", "_b"))
        rhos = [
            stats.spearmanr(
                [row.phi_L2_w, row.phi_L3_w, row.phi_L4_w, row.phi_L5_w],
                [row.phi_L2_b, row.phi_L3_b, row.phi_L4_b, row.phi_L5_b],
            ).statistic
            for row in m.itertuples(index=False)
        ]
        rhos = np.asarray(rhos, dtype=float)
        win_sum_rows.append({
            "radius_km": r_km,
            "n_urtz": len(m),
            "spearman_median": float(np.nanmedian(rhos)),
            "spearman_q25": float(np.nanquantile(rhos, 0.25)),
            "spearman_q75": float(np.nanquantile(rhos, 0.75)),
            "top_contributor_agreement_pct": float((m["top_group"] == m["top_shapley_group"]).mean() * 100.0),
            "lift_median_pct": float(m["lift_L2_L4"].median() * 100.0),
            "lift_below_10pct_share": float((m["lift_L2_L4"] < 0.10).mean() * 100.0),
            "dup_share_median_pct": float(m["dup_share_L2_L4"].median() * 100.0),
        })
    win_sum = pd.DataFrame(win_sum_rows)
    win_sum.to_csv(OUT_RES / "eq6933_windows_6_9_12km_summary.csv", index=False)

    print(f"Finished 6/9/12 km windows in {time.time() - t2:.1f}s (total {time.time() - t0:.1f}s)")
    print("\n=== EPSG:6933 24-DEFINITION STABILITY RANGE (23 alt defs) ===")
    alt = stab_df[stab_df["setting"] != BASELINE_SETTING]
    print(f"Rank rho: {alt['rank_rho_vs_baseline'].min():.3f}-{alt['rank_rho_vs_baseline'].max():.3f}")
    print(f"Top agree: {alt['top_agreement_vs_baseline'].min()*100:.1f}-{alt['top_agreement_vs_baseline'].max()*100:.1f}%")
    print(f"L2/L4 first: {alt['L2_or_L4_first_share'].min()*100:.1f}-{alt['L2_or_L4_first_share'].max()*100:.1f}%")
    print(f"L2+L4 I<0 defs: {(stab_df['I_L2_L4_median'] < 0).sum()}/24, range {stab_df['I_L2_L4_median'].min():.4f} to {stab_df['I_L2_L4_median'].max():.4f}")

    print("\n=== EPSG:6933 499-NULL CONTRIBUTIONS (CorePC) ===")
    print(c_df[c_df["metric"] == "CorePC"].to_string(index=False))
    print(f"Median changed non-core nodes per replicate: {typ_df['changed_node_share_median'].median()*100:.1f}% "
          f"(range {typ_df['changed_node_share_median'].min()*100:.1f}-{typ_df['changed_node_share_median'].max()*100:.1f}%)")

    print("\n=== EPSG:6933 499-NULL PAIRWISE INTERACTIONS (CorePC) ===")
    print(i_df.to_string(index=False))

    print("\n=== EPSG:6933 499-NULL D/E DECOMPOSITION ===")
    print(de_df[de_df["pair"].isin(["L2+L4", "L2+L5"])].to_string(index=False))

    print("\n=== EPSG:6933 ORDER-FREE TYPOLOGY ===")
    for tname, sub in typ_df.groupby("order_free_typology"):
        print(f"  {tname:36s}: n={len(sub):3d} ({len(sub)/len(typ_df)*100:4.1f}%), med_lift={sub['lift_L2_L4'].median()*100:5.2f}%")

    print("\n=== EPSG:6933 6/9/12 KM WINDOWS SUMMARY ===")
    print(win_sum.to_string(index=False))


if __name__ == "__main__":
    main()
