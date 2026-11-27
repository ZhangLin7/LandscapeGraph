"""Compute continuous cost-weighted CorePC_w and exact D/E decomposition across 30
resistance-dispersal scenarios (rho in {1, 2, 5, 10, 20}, D50 in {250 m..inf}) in EPSG:6933."""
from __future__ import annotations

from pathlib import Path
import sys
import time

from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components, dijkstra

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from figure_style import COLORS, clean_axis, export_figure, new_figure, panel_label  # noqa: E402

OUT_ROOT = ROOT
OUT_RES = OUT_ROOT / "results"
OUT_FIG = OUT_ROOT / "figures"
CACHE = OUT_ROOT / "cache_eq6933"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

PIXEL_M = 30.0
DIAG_M = PIXEL_M * np.sqrt(2.0)
RHO_LIST = (1.0, 2.0, 5.0, 10.0, 20.0)
D50_LIST = (250.0, 500.0, 1000.0, 2000.0, 5000.0, np.inf)
MAX_SOURCES = 45       # top L1 patches covering >= 95% of L1 area (capped at 45)
TARGET_COV = 0.96
DIJKSTRA_LIMIT = 40000.0  # at D50=5000m, exp(-ln2 * 40000/5000) = 2^-8 = 0.0039
N_BOOT = 2000
SEED = 20261125


def build_weighted_grid_graph(
    arr: np.ndarray,
    l1_lbl: np.ndarray,
    l1_lut: np.ndarray,
    n_l1_valid: int,
    active_l2: bool,
    active_l4: bool,
    rho: float,
) -> sparse.csr_matrix:
    """Build exact 8-connected 30m pixel-grid cost graph where every retained
    L1 patch is contracted into a zero-cost supernode (0..n_l1_valid-1) and
    active matrix pixels (L2/L4) carry midpoint resistance r_k * step_length."""
    h, w = arr.shape
    node_id = np.full((h, w), -1, dtype=np.int32)
    l1_mask = l1_lbl > 0
    node_id[l1_mask] = l1_lut[l1_lbl[l1_mask]]

    mat_mask = np.zeros((h, w), dtype=bool)
    if active_l2:
        mat_mask |= (arr == 2)
    if active_l4:
        mat_mask |= (arr == 4)

    mat_flat = np.flatnonzero(mat_mask)
    n_mat = len(mat_flat)
    if n_mat == 0:
        return sparse.csr_matrix((n_l1_valid, n_l1_valid), dtype=np.float32)

    node_id.ravel()[mat_flat] = np.arange(n_l1_valid, n_l1_valid + n_mat, dtype=np.int32)
    n_nodes = n_l1_valid + n_mat

    res = np.zeros((h, w), dtype=np.float32)
    if active_l2:
        res[arr == 2] = 1.0
    if active_l4:
        res[arr == 4] = float(rho)

    us, vs, ws = [], [], []
    for dr, dc, dist in ((0, 1, PIXEL_M), (1, 0, PIXEL_M), (1, 1, DIAG_M), (1, -1, DIAG_M)):
        r0 = slice(0, h - dr) if dr >= 0 else slice(-dr, h)
        r1 = slice(dr, h) if dr >= 0 else slice(0, h + dr)
        c0 = slice(0, w - dc) if dc >= 0 else slice(-dc, w)
        c1 = slice(dc, w) if dc >= 0 else slice(0, w + dc)
        u = node_id[r0, c0]
        v = node_id[r1, c1]
        ok = (u >= 0) & (v >= 0) & (u != v)
        if not np.any(ok):
            continue
        uo = u[ok]
        vo = v[ok]
        cost = 0.5 * (res[r0, c0][ok] + res[r1, c1][ok]) * np.float32(dist)
        lo = np.minimum(uo, vo)
        hi = np.maximum(uo, vo)
        us.append(lo)
        vs.append(hi)
        ws.append(cost)

    if not us:
        return sparse.csr_matrix((n_nodes, n_nodes), dtype=np.float32)

    u_all = np.concatenate(us)
    v_all = np.concatenate(vs)
    w_all = np.concatenate(ws)

    # Deduplicate parallel supernode-pixel contacts by keeping strictly minimum cost
    order = np.lexsort((w_all, v_all, u_all))
    u_s = u_all[order]
    v_s = v_all[order]
    w_s = w_all[order]
    keep = np.ones(len(u_s), dtype=bool)
    keep[1:] = (u_s[1:] != u_s[:-1]) | (v_s[1:] != v_s[:-1])
    return sparse.csr_matrix((w_s[keep], (u_s[keep], v_s[keep])), shape=(n_nodes, n_nodes))


def binary_reachability_matrix(adj: sparse.csr_matrix, k: int) -> np.ndarray:
    """Exact 0/1 reachability among nodes 0..k-1 (D50 = inf limit)."""
    if adj.nnz == 0:
        return np.eye(k, dtype=np.float64)
    _, labels = connected_components(adj, directed=False)
    lbl_k = labels[:k]
    return (lbl_k[:, None] == lbl_k[None, :]).astype(np.float64)


def evaluate_urtz(patch_id: int) -> list[dict[str, float | int]]:
    z = np.load(CACHE / f"urtz_{patch_id}_eq6933.npz")
    arr = z["raster"]
    struct = np.ones((3, 3), dtype=np.uint8)
    l1_lbl, n_l1_raw = ndimage.label(arr == 1, structure=struct)
    if n_l1_raw == 0:
        return []
    counts = np.bincount(l1_lbl.ravel())[1:]
    valid_raw_ids = np.flatnonzero(counts >= 2) + 1  # >= 1,800 m^2 (>= 1,000 m^2)
    valid_counts = counts[valid_raw_ids - 1]
    n_l1_valid = len(valid_raw_ids)
    if n_l1_valid == 0:
        return []

    # Sort all retained L1 patches descending by area so 0..K-1 are the focal core patches
    order = np.argsort(valid_counts)[::-1]
    sorted_raw_ids = valid_raw_ids[order]
    sorted_counts = valid_counts[order].astype(np.float64)
    total_l1 = float(sorted_counts.sum())
    cum_cov = np.cumsum(sorted_counts) / total_l1
    k_need = int(np.searchsorted(cum_cov, TARGET_COV) + 1)
    k = min(n_l1_valid, max(2, min(k_need, MAX_SOURCES)))
    cov = float(sorted_counts[:k].sum() / total_l1)

    # Renormalized weights among top-k core patches (with exact coverage tracked)
    w_k = sorted_counts[:k] / sorted_counts[:k].sum()
    W = np.outer(w_k, w_k)
    off_diag = ~np.eye(k, dtype=bool)
    pc_base = float(np.sum(w_k ** 2))

    l1_lut = np.full(n_l1_raw + 1, -1, dtype=np.int32)
    l1_lut[sorted_raw_ids] = np.arange(n_l1_valid, dtype=np.int32)
    src_idx = np.arange(k, dtype=np.int32)

    # 1. Coalition {L2} alone (r_L2 = 1; independent of rho)
    adj_l2 = build_weighted_grid_graph(arr, l1_lbl, l1_lut, n_l1_valid, True, False, 1.0)
    dist_l2 = dijkstra(adj_l2, directed=False, indices=src_idx, limit=DIJKSTRA_LIMIT)[:, :k]
    bin_l2 = binary_reachability_matrix(adj_l2, k)

    # 2. Coalition {L4} alone at rho = 1 (exact linear scaling: dist(rho) = rho * dist(1))
    adj_l4 = build_weighted_grid_graph(arr, l1_lbl, l1_lut, n_l1_valid, False, True, 1.0)
    dist_l4_unit = dijkstra(adj_l4, directed=False, indices=src_idx, limit=DIJKSTRA_LIMIT)[:, :k]
    bin_l4 = binary_reachability_matrix(adj_l4, k)

    # 3. Coalition {L2, L4} for each rho in RHO_LIST
    dist_joint_by_rho: dict[float, np.ndarray] = {}
    bin_joint = None
    for rho in RHO_LIST:
        adj_j = build_weighted_grid_graph(arr, l1_lbl, l1_lut, n_l1_valid, True, True, rho)
        if bin_joint is None:
            bin_joint = binary_reachability_matrix(adj_j, k)
        dist_joint_by_rho[rho] = dijkstra(
            adj_j, directed=False, indices=src_idx, limit=DIJKSTRA_LIMIT
        )[:, :k]

    records: list[dict[str, float | int]] = []
    ln2 = np.log(2.0)

    for rho in RHO_LIST:
        dist_l4 = dist_l4_unit * rho
        dist_j = dist_joint_by_rho[rho]
        for d50 in D50_LIST:
            if np.isinf(d50):
                p2 = bin_l2
                p4 = bin_l4
                p24 = bin_joint
            else:
                alpha = ln2 / d50
                p2 = np.where(np.isfinite(dist_l2), np.exp(-alpha * dist_l2), 0.0)
                p4 = np.where(np.isfinite(dist_l4), np.exp(-alpha * dist_l4), 0.0)
                p24 = np.where(np.isfinite(dist_j), np.exp(-alpha * dist_j), 0.0)
                np.fill_diagonal(p2, 1.0)
                np.fill_diagonal(p4, 1.0)
                np.fill_diagonal(p24, 1.0)
                # Enforce exact monotonicity against tiny float rounding
                p24 = np.maximum(p24, np.maximum(p2, p4))

            pc2 = float(np.sum(W * p2))
            pc4 = float(np.sum(W * p4))
            pc24 = float(np.sum(W * p24))
            g2 = pc2 - pc_base
            g4 = pc4 - pc_base
            g24 = pc24 - pc_base

            # Exact continuous relation-level decomposition (empty background C = empty)
            # p_empty(u, v) = 0 for u != v
            D_val = float(np.sum(W[off_diag] * np.minimum(p2[off_diag], p4[off_diag])))
            E_val = float(
                np.sum(W[off_diag] * (p24[off_diag] - np.maximum(p2[off_diag], p4[off_diag])))
            )
            I_val = g24 - g2 - g4
            closure_err = abs(I_val - (E_val - D_val))

            better = max(g2, g4)
            lift = (g24 / better - 1.0) if better > 1e-12 else np.nan
            dup_share = D_val / (D_val + E_val) if (D_val + E_val) > 1e-12 else np.nan
            emergent_share = E_val / (D_val + E_val) if (D_val + E_val) > 1e-12 else np.nan
            add_l4_on_l2 = (g24 - g2) / g2 if g2 > 1e-12 else np.nan
            add_l2_on_l4 = (g24 - g4) / g4 if g4 > 1e-12 else np.nan
            gain_ratio_l4_l2 = g4 / g2 if g2 > 1e-12 else np.nan

            records.append(
                {
                    "Patch_ID": int(patch_id),
                    "n_core_eval": int(k),
                    "core_area_cov": cov,
                    "rho": float(rho),
                    "D50_m": float(d50),
                    "CorePC_base": pc_base,
                    "CorePC_L2": pc2,
                    "CorePC_L4": pc4,
                    "CorePC_L2_L4": pc24,
                    "gain_L2": g2,
                    "gain_L4": g4,
                    "gain_joint": g24,
                    "I_empty": I_val,
                    "D_empty": D_val,
                    "E_empty": E_val,
                    "closure_err": closure_err,
                    "dup_share": dup_share,
                    "emergent_share": emergent_share,
                    "lift": lift,
                    "add_L4_given_L2": add_l4_on_l2,
                    "add_L2_given_L4": add_l2_on_l4,
                    "gain_ratio_L4_to_L2": gain_ratio_l4_l2,
                    "L2_stronger": int(g2 >= g4),
                }
            )
    return records


def group_boot_median(values: np.ndarray, groups: np.ndarray, rng: np.random.Generator):
    tmp = pd.DataFrame({"v": values, "g": groups}).dropna()
    if len(tmp) == 0:
        return np.nan, np.nan, np.nan
    gm = tmp.groupby("g")["v"].mean().to_numpy(dtype=float)
    est = float(np.median(gm))
    boots = np.array(
        [np.median(rng.choice(gm, len(gm), replace=True)) for _ in range(N_BOOT)]
    )
    return est, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def plot_resistance_figure(summary: pd.DataFrame) -> None:
    fig = new_figure(190, 146)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30, left=0.09, right=0.97, top=0.94, bottom=0.10)

    d50_labels = {
        250.0: "250 m",
        500.0: "500 m",
        1000.0: "1 km",
        2000.0: "2 km",
        5000.0: "5 km",
        np.inf: "∞ (binary)",
    }
    d50_colors = {
        250.0: "#B64F4A",
        500.0: "#D18B43",
        1000.0: "#238A82",
        2000.0: "#4F7FA7",
        5000.0: "#6B5B95",
        np.inf: "#1D2925",
    }
    x_pos = np.arange(len(RHO_LIST))
    x_ticks = [f"{int(r)}×" for r in RHO_LIST]
    xlabel_rho = r"Cropland-to-shrub resistance ratio ($\rho = r_{\mathrm{L4}} / r_{\mathrm{L2}}$)"

    # (a) Duplicate share D / (D + E)
    ax = fig.add_subplot(gs[0, 0])
    for d50 in D50_LIST:
        sub = summary[summary["D50_m"] == d50].sort_values("rho")
        y = sub["dup_share_urtz_median"].to_numpy() * 100.0
        ls = "--" if np.isinf(d50) else "-"
        mk = "s" if np.isinf(d50) else "o"
        ax.plot(x_pos, y, marker=mk, ms=4.0, lw=1.4, ls=ls, color=d50_colors[d50], label=d50_labels[d50])
    ax.set_xticks(x_pos, x_ticks)
    ax.set_xlabel(xlabel_rho)
    ax.set_ylabel(r"Duplicate reconnection share $D/(D+E)$ (%)")
    ax.set_ylim(84, 101.5)
    clean_axis(ax, grid_axis="y")
    ax.legend(title=r"Dispersal scale $D_{50}$", title_fontsize=6.5, fontsize=6.2, loc="lower left", ncol=2)
    panel_label(ax, "a", x=-0.16, y=1.04)

    # (b) Symmetric lift over the better single group
    ax = fig.add_subplot(gs[0, 1])
    for d50 in D50_LIST:
        sub = summary[summary["D50_m"] == d50].sort_values("rho")
        y = sub["lift_urtz_median"].to_numpy() * 100.0
        ls = "--" if np.isinf(d50) else "-"
        mk = "s" if np.isinf(d50) else "o"
        ax.plot(x_pos, y, marker=mk, ms=4.0, lw=1.4, ls=ls, color=d50_colors[d50], label=d50_labels[d50])
    ax.axhline(10.0, color=COLORS["muted"], lw=0.8, ls=":")
    ax.text(len(RHO_LIST) - 1, 10.35, "10% threshold", ha="right", va="bottom", fontsize=6.2, color=COLORS["muted"])
    ax.set_xticks(x_pos, x_ticks)
    ax.set_xlabel(xlabel_rho)
    ax.set_ylabel("Median symmetric lift (%)")
    ax.set_ylim(-0.3, 11.2)
    clean_axis(ax, grid_axis="y")
    panel_label(ax, "b", x=-0.16, y=1.04)

    # (c) Asymmetric substitution: Add L2 to L4 vs Add L4 to L2
    ax = fig.add_subplot(gs[1, 0])
    for d50, ls, alpha_l in ((500.0, "--", 0.9), (1000.0, "-", 1.0), (2000.0, ":", 0.9)):
        sub = summary[summary["D50_m"] == d50].sort_values("rho")
        y_l2_on_l4 = sub["add_L2_given_L4_median"].to_numpy() * 100.0
        y_l4_on_l2 = sub["add_L4_given_L2_median"].to_numpy() * 100.0
        tag = d50_labels[d50]
        ax.plot(x_pos, y_l2_on_l4, marker="o", ms=3.8, lw=1.4, ls=ls, alpha=alpha_l,
                color=COLORS["L2"], label=f"Add L2 to L4 ({tag})")
        ax.plot(x_pos, y_l4_on_l2, marker="^", ms=3.8, lw=1.4, ls=ls, alpha=alpha_l,
                color=COLORS["L4"], label=f"Add L4 to L2 ({tag})")
    ax.set_yscale("log")
    ax.set_ylim(0.25, 4500)
    ax.set_xticks(x_pos, x_ticks)
    ax.set_xlabel(xlabel_rho)
    ax.set_ylabel("Conditional gain over single group (%, log)")
    clean_axis(ax, grid_axis="y")
    ax.legend(fontsize=5.8, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.8)
    ax.annotate("Shrub–grass rescues cropland", xy=(3.0, 140), xytext=(1.75, 22),
                fontsize=6.1, color=COLORS["L2"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COLORS["L2"], lw=0.8))
    ax.annotate("Cropland adds little to shrub–grass", xy=(3.0, 1.8), xytext=(0.45, 0.42),
                fontsize=6.1, color=COLORS["L4"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COLORS["L4"], lw=0.8))
    panel_label(ax, "c", x=-0.16, y=1.04)

    # (d) Share of URTZs where shrub-grass (L2) outperforms cropland (L4) standalone
    ax = fig.add_subplot(gs[1, 1])
    for d50 in D50_LIST:
        sub = summary[summary["D50_m"] == d50].sort_values("rho")
        y = sub["L2_stronger_share"].to_numpy() * 100.0
        ls = "--" if np.isinf(d50) else "-"
        mk = "s" if np.isinf(d50) else "o"
        ax.plot(x_pos, y, marker=mk, ms=4.0, lw=1.4, ls=ls, color=d50_colors[d50], label=d50_labels[d50])
    ax.axhline(50.0, color=COLORS["muted"], lw=0.8, ls=":")
    ax.set_xticks(x_pos, x_ticks)
    ax.set_xlabel(xlabel_rho)
    ax.set_ylabel("URTZs where shrub–grass > cropland (%)")
    ax.set_ylim(45, 102)
    clean_axis(ax, grid_axis="y")
    panel_label(ax, "d", x=-0.16, y=1.04)

    export_figure(fig, OUT_FIG / "Fig_Resistance_Sensitivity")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    eq = pd.read_csv(OUT_RES / "equal_area_urtz_summary.csv")
    patch_ids = eq["Patch_ID"].astype(int).tolist()
    groups_map = eq.set_index("Patch_ID")["overlap_group"].to_dict()

    nested = Parallel(n_jobs=6, backend="loky")(
        delayed(evaluate_urtz)(pid) for pid in patch_ids
    )
    rows = [r for sub in nested for r in sub]
    df = pd.DataFrame(rows)
    df["overlap_group"] = df["Patch_ID"].map(groups_map)
    df.to_csv(OUT_RES / "resistance_sensitivity_per_urtz.csv", index=False)

    # Aggregate summary across all 30 scenarios
    rng = np.random.default_rng(SEED)
    sum_rows = []
    for (rho, d50), sub in df.groupby(["rho", "D50_m"], sort=True):
        # Filter to URTZs with non-trivial baseline fragmentation (gain_joint > 1e-6)
        frag = sub[sub["gain_joint"] > 1e-6]
        d_grp, d_lo, d_hi = group_boot_median(sub["D_empty"].to_numpy(), sub["overlap_group"].to_numpy(), rng)
        e_grp, e_lo, e_hi = group_boot_median(sub["E_empty"].to_numpy(), sub["overlap_group"].to_numpy(), rng)
        lift_grp, lift_lo, lift_hi = group_boot_median(frag["lift"].to_numpy(), frag["overlap_group"].to_numpy(), rng)
        sum_rows.append(
            {
                "rho": rho,
                "D50_m": d50,
                "n_urtz": len(sub),
                "n_active": len(frag),
                "median_core_cov": float(sub["core_area_cov"].median()),
                "max_closure_err": float(sub["closure_err"].max()),
                "CorePC_L2_median": float(sub["CorePC_L2"].median()),
                "CorePC_L4_median": float(sub["CorePC_L4"].median()),
                "CorePC_joint_median": float(sub["CorePC_L2_L4"].median()),
                "D_group_median": d_grp,
                "E_group_median": e_grp,
                "dup_share_group_ratio": d_grp / (d_grp + e_grp) if (d_grp + e_grp) > 0 else np.nan,
                "dup_share_urtz_median": float(frag["dup_share"].median()),
                "dup_share_urtz_q25": float(frag["dup_share"].quantile(0.25)),
                "dup_share_urtz_q75": float(frag["dup_share"].quantile(0.75)),
                "emergent_share_urtz_median": float(frag["emergent_share"].median()),
                "lift_urtz_median": float(frag["lift"].median()),
                "lift_urtz_q25": float(frag["lift"].quantile(0.25)),
                "lift_urtz_q75": float(frag["lift"].quantile(0.75)),
                "lift_below_10pct_share": float((frag["lift"] < 0.10).mean()),
                "lift_group_median": lift_grp,
                "lift_group_ci_lo": lift_lo,
                "lift_group_ci_hi": lift_hi,
                "add_L4_given_L2_median": float(frag["add_L4_given_L2"].median()),
                "add_L2_given_L4_median": float(frag["add_L2_given_L4"].median()),
                "gain_ratio_L4_to_L2_median": float(frag["gain_ratio_L4_to_L2"].median()),
                "L2_stronger_share": float(frag["L2_stronger"].mean()),
            }
        )
    summary = pd.DataFrame(sum_rows)
    summary.to_csv(OUT_RES / "resistance_sensitivity_summary.csv", index=False)
    plot_resistance_figure(summary)

    print(f"Completed resistance sensitivity (405 URTZs x 30 scenarios) in {time.time() - t0:.1f}s")
    print(f"Max exact closure error |I - (E - D)| across all 12,150 evaluations: {df['closure_err'].max():.2e}")
    print(f"Median focal L1 area coverage: {df['core_area_cov'].median()*100:.2f}%")
    print("\n=== RESISTANCE SENSITIVITY SUMMARY (selected columns) ===")
    cols = [
        "rho", "D50_m", "dup_share_urtz_median", "emergent_share_urtz_median",
        "lift_urtz_median", "lift_below_10pct_share",
        "add_L4_given_L2_median", "add_L2_given_L4_median", "L2_stronger_share"
    ]
    print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot_resistance_figure(pd.read_csv(OUT_RES / "resistance_sensitivity_summary.csv"))
        print("Replotted Fig_Resistance_Sensitivity")
    else:
        main()
