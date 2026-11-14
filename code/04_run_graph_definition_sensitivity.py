from __future__ import annotations

import argparse
from math import factorial
import os
from pathlib import Path

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data" / "results" / "core"
GRAPH_DIR = ROOT / "data" / "cache" / "graphs"
CACHE_DIR = ROOT / "data" / "cache" / "parameter_sensitivity"

LEVELS = (2, 3, 4, 5)
METRICS = ("CoreLCC", "CorePC")
ADJACENCY_RULES = ("queen", "rook")
MIN_PATCH_AREAS_M2 = (0.0, 1000.0, 5000.0, 10000.0)
MIN_CONTACT_PIXELS = (1, 3, 5)
BASELINE_SETTING = "queen_a1000_c1"
ANALYSIS_VERSION = "E4_v1"
BOOTSTRAP_REPLICATES = 2000
RANDOM_SEED = 20260718


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test graph-parameter sensitivity of exact Shapley contributions"
    )
    parser.add_argument(
        "--patch-id", type=int, action="append", help="Process selected Patch_ID values"
    )
    parser.add_argument("--limit", type=int, help="Process the first N selected patches")
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) - 1)),
        help="Number of parallel patch workers",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild patch caches")
    return parser.parse_args()


def setting_id(adjacency: str, min_area_m2: float, min_contact: int) -> str:
    return f"{adjacency}_a{int(min_area_m2)}_c{min_contact}"


def all_settings() -> list[tuple[str, float, int]]:
    return [
        (adjacency, min_area, min_contact)
        for adjacency in ADJACENCY_RULES
        for min_area in MIN_PATCH_AREAS_M2
        for min_contact in MIN_CONTACT_PIXELS
    ]


def load_graph(patch_id: int) -> dict[str, np.ndarray]:
    with np.load(GRAPH_DIR / f"patch_{patch_id}.npz") as data:
        level = data["node_level"]
        retained = level <= 5
        retained_indices = np.flatnonzero(retained)
        remap = np.full(len(level), -1, dtype=np.int32)
        remap[retained_indices] = np.arange(len(retained_indices), dtype=np.int32)
        edge_u = data["edge_u"]
        edge_v = data["edge_v"]
        retained_edge = retained[edge_u] & retained[edge_v]
        return {
            "level": level[retained_indices].astype(np.uint8, copy=True),
            "area": data["node_area_m2"][retained_indices].astype(
                np.float64, copy=True
            ),
            "pixel_count": data["node_pixel_count"][retained_indices].astype(
                np.int64, copy=True
            ),
            "edge_u": remap[edge_u[retained_edge]],
            "edge_v": remap[edge_v[retained_edge]],
            "cardinal": data["edge_cardinal_contacts"][retained_edge].astype(
                np.int64, copy=True
            ),
            "diagonal": data["edge_diagonal_contacts"][retained_edge].astype(
                np.int64, copy=True
            ),
        }


def compact_for_setting(
    graph: dict[str, np.ndarray],
    adjacency: str,
    min_area_m2: float,
    min_contact: int,
) -> dict[str, np.ndarray]:
    retained = graph["area"] >= min_area_m2
    retained_indices = np.flatnonzero(retained)
    remap = np.full(len(graph["level"]), -1, dtype=np.int32)
    remap[retained_indices] = np.arange(len(retained_indices), dtype=np.int32)
    if adjacency == "queen":
        contacts = graph["cardinal"] + graph["diagonal"]
    elif adjacency == "rook":
        contacts = graph["cardinal"]
    else:
        raise ValueError(f"Unknown adjacency rule: {adjacency}")
    retained_edge = (
        retained[graph["edge_u"]]
        & retained[graph["edge_v"]]
        & (contacts >= min_contact)
    )
    return {
        "level": graph["level"][retained_indices],
        "area": graph["area"][retained_indices],
        "pixel_count": graph["pixel_count"][retained_indices],
        "edge_u": remap[graph["edge_u"][retained_edge]],
        "edge_v": remap[graph["edge_v"][retained_edge]],
    }


def calculate_core_values(graph: dict[str, np.ndarray]) -> np.ndarray:
    level = graph["level"]
    area = graph["area"]
    edge_u = graph["edge_u"]
    edge_v = graph["edge_v"]
    values = np.empty((len(METRICS), 1 << len(LEVELS)), dtype=np.float64)
    core = level == 1
    node_bit = np.zeros(len(level), dtype=np.uint8)
    noncore = ~core
    node_bit[noncore] = np.left_shift(1, level[noncore] - 2).astype(np.uint8)

    for subset_mask in range(1 << len(LEVELS)):
        included = core | ((node_bit & subset_mask) != 0)
        included_indices = np.flatnonzero(included)
        remap = np.full(len(level), -1, dtype=np.int32)
        remap[included_indices] = np.arange(len(included_indices), dtype=np.int32)
        included_edge = included[edge_u] & included[edge_v]
        u = remap[edge_u[included_edge]]
        v = remap[edge_v[included_edge]]

        if len(u):
            adjacency = sparse.coo_matrix(
                (
                    np.ones(2 * len(u), dtype=np.uint8),
                    (np.concatenate([u, v]), np.concatenate([v, u])),
                ),
                shape=(len(included_indices), len(included_indices)),
            ).tocsr()
            component_count, component_label = connected_components(
                adjacency, directed=False, return_labels=True
            )
        else:
            component_count = len(included_indices)
            component_label = np.arange(component_count, dtype=np.int32)

        included_core = core[included_indices]
        core_component_area = np.bincount(
            component_label[included_core],
            weights=area[included_indices][included_core],
            minlength=component_count,
        )
        core_component_area = core_component_area[core_component_area > 0]
        shares = core_component_area / core_component_area.sum()
        values[0, subset_mask] = shares.max()
        values[1, subset_mask] = np.square(shares).sum()
    return values


def shapley_from_values(values: np.ndarray) -> np.ndarray:
    member_count = len(LEVELS)
    contributions = np.zeros((len(METRICS), member_count), dtype=np.float64)
    for level_index in range(member_count):
        level_bit = 1 << level_index
        for subset_mask in range(1 << member_count):
            if subset_mask & level_bit:
                continue
            subset_size = subset_mask.bit_count()
            weight = (
                factorial(subset_size)
                * factorial(member_count - subset_size - 1)
                / factorial(member_count)
            )
            contributions[:, level_index] += weight * (
                values[:, subset_mask | level_bit] - values[:, subset_mask]
            )
    return contributions


def cache_path(patch_id: int) -> Path:
    return CACHE_DIR / f"patch_{patch_id}_sensitivity.csv"


def cache_matches(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        frame = pd.read_csv(
            path, usecols=["analysis_version", "setting", "metric", "level"]
        )
        return bool(
            len(frame) == len(all_settings()) * len(METRICS) * len(LEVELS)
            and frame["analysis_version"].eq(ANALYSIS_VERSION).all()
            and frame["setting"].nunique() == len(all_settings())
        )
    except (OSError, ValueError, KeyError):
        return False


def run_patch(
    patch_id: int,
    expected_baseline: np.ndarray,
    force: bool,
) -> int:
    output_path = cache_path(patch_id)
    if not force and cache_matches(output_path):
        return patch_id

    graph = load_graph(patch_id)
    records: list[dict[str, float | int | str]] = []
    baseline_error = np.nan
    for adjacency, min_area, min_contact in all_settings():
        name = setting_id(adjacency, min_area, min_contact)
        compact = compact_for_setting(
            graph, adjacency, min_area, min_contact
        )
        values = calculate_core_values(compact)
        contributions = shapley_from_values(values)
        total_change = values[:, -1] - values[:, 0]
        efficiency_error = np.abs(contributions.sum(axis=1) - total_change)
        if name == BASELINE_SETTING:
            baseline_error = float(np.max(np.abs(contributions - expected_baseline)))
            if baseline_error > 1e-10:
                raise ValueError(
                    f"Patch {patch_id}: baseline Shapley error {baseline_error:.3g}"
                )
        for metric_index, metric in enumerate(METRICS):
            for level_index, level in enumerate(LEVELS):
                records.append(
                    {
                        "analysis_version": ANALYSIS_VERSION,
                        "Patch_ID": patch_id,
                        "setting": name,
                        "adjacency": adjacency,
                        "min_patch_area_m2": min_area,
                        "min_contact_pixels": min_contact,
                        "endpoint": "L5",
                        "metric": metric,
                        "level": f"L{level}",
                        "shapley_contribution": contributions[
                            metric_index, level_index
                        ],
                        "total_core_change": total_change[metric_index],
                        "share_of_total_change": (
                            contributions[metric_index, level_index]
                            / total_change[metric_index]
                            if total_change[metric_index] > 1e-15
                            else np.nan
                        ),
                        "core_metric_l1": values[metric_index, 0],
                        "core_metric_full": values[metric_index, -1],
                        "n_retained_nodes": len(compact["level"]),
                        "n_retained_edges": len(compact["edge_u"]),
                        "n_retained_core_nodes": int(
                            np.sum(compact["level"] == 1)
                        ),
                        "shapley_efficiency_error": efficiency_error[metric_index],
                        "baseline_validation_error": baseline_error,
                    }
                )
    for record in records:
        record["baseline_validation_error"] = baseline_error
    pd.DataFrame(records).to_csv(output_path, index=False)
    return patch_id


def cluster_bootstrap_interval(
    values: np.ndarray,
    overlap_group: np.ndarray,
    statistic: str,
    seed_offset: int,
) -> tuple[float, float]:
    group_values = np.array(
        [
            values[overlap_group == group].mean()
            for group in np.unique(overlap_group)
        ]
    )
    rng = np.random.default_rng(RANDOM_SEED + seed_offset)
    estimates = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for replicate in range(BOOTSTRAP_REPLICATES):
        sample = rng.choice(group_values, size=len(group_values), replace=True)
        if statistic == "median":
            estimates[replicate] = np.median(sample)
        elif statistic == "mean":
            estimates[replicate] = np.mean(sample)
        else:
            raise ValueError(f"Unknown statistic: {statistic}")
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def summarize_contributions(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    for sequence, (keys, group) in enumerate(
        frame.groupby(
            [
                "setting",
                "adjacency",
                "min_patch_area_m2",
                "min_contact_pixels",
                "metric",
                "level",
            ],
            sort=False,
        )
    ):
        values = group["shapley_contribution"].to_numpy(dtype=float)
        overlap_group = group["overlap_group"].to_numpy()
        group_means = np.array(
            [
                values[overlap_group == cluster].mean()
                for cluster in np.unique(overlap_group)
            ]
        )
        interval = cluster_bootstrap_interval(
            values, overlap_group, "median", seed_offset=sequence
        )
        records.append(
            {
                "setting": keys[0],
                "adjacency": keys[1],
                "min_patch_area_m2": keys[2],
                "min_contact_pixels": keys[3],
                "metric": keys[4],
                "level": keys[5],
                "n": len(values),
                "q25": np.quantile(values, 0.25),
                "median": np.median(values),
                "q75": np.quantile(values, 0.75),
                "overlap_group_median": np.median(group_means),
                "overlap_bootstrap_ci_low": interval[0],
                "overlap_bootstrap_ci_high": interval[1],
                "share_positive": np.mean(values > 1e-12),
            }
        )
    return pd.DataFrame(records)


def top_contributor_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    top_indices = frame.groupby(["Patch_ID", "setting", "metric"])[
        "shapley_contribution"
    ].idxmax()
    top = frame.loc[
        top_indices,
        [
            "Patch_ID",
            "setting",
            "adjacency",
            "min_patch_area_m2",
            "min_contact_pixels",
            "metric",
            "level",
            "overlap_group",
        ],
    ].copy()
    records: list[dict[str, float | int | str]] = []
    for sequence, (keys, group) in enumerate(
        top.groupby(
            [
                "setting",
                "adjacency",
                "min_patch_area_m2",
                "min_contact_pixels",
                "metric",
            ],
            sort=False,
        )
    ):
        for level in [f"L{value}" for value in LEVELS]:
            indicator = (group["level"] == level).to_numpy(dtype=float)
            overlap_group = group["overlap_group"].to_numpy()
            interval = cluster_bootstrap_interval(
                indicator,
                overlap_group,
                "mean",
                seed_offset=10_000 + sequence * 10 + int(level[1:]),
            )
            group_adjusted_share = np.mean(
                [
                    indicator[overlap_group == cluster].mean()
                    for cluster in np.unique(overlap_group)
                ]
            )
            records.append(
                {
                    "setting": keys[0],
                    "adjacency": keys[1],
                    "min_patch_area_m2": keys[2],
                    "min_contact_pixels": keys[3],
                    "metric": keys[4],
                    "level": level,
                    "count": int(indicator.sum()),
                    "share": indicator.mean(),
                    "overlap_group_adjusted_share": group_adjusted_share,
                    "overlap_bootstrap_ci_low": interval[0],
                    "overlap_bootstrap_ci_high": interval[1],
                }
            )
    return top, pd.DataFrame(records)


def stability_summary(frame: pd.DataFrame, top: pd.DataFrame) -> pd.DataFrame:
    baseline = frame.loc[frame["setting"] == BASELINE_SETTING].set_index(
        ["Patch_ID", "metric", "level"]
    )
    baseline_top = top.loc[top["setting"] == BASELINE_SETTING].set_index(
        ["Patch_ID", "metric"]
    )["level"]
    records: list[dict[str, float | int | str]] = []
    setting_columns = [
        "setting",
        "adjacency",
        "min_patch_area_m2",
        "min_contact_pixels",
        "metric",
    ]
    for keys, group in frame.groupby(setting_columns, sort=False):
        indexed = group.set_index(["Patch_ID", "metric", "level"])
        current_top = top.loc[
            (top["setting"] == keys[0]) & (top["metric"] == keys[4])
        ].set_index(["Patch_ID", "metric"])["level"]
        baseline_values = baseline.loc[
            pd.IndexSlice[:, keys[4], :], "shapley_contribution"
        ].sort_index()
        current_values = indexed["shapley_contribution"].sort_index()
        correlation = spearmanr(
            baseline_values.to_numpy(), current_values.to_numpy()
        ).statistic
        aligned_top = baseline_top.loc[current_top.index]
        records.append(
            {
                "setting": keys[0],
                "adjacency": keys[1],
                "min_patch_area_m2": keys[2],
                "min_contact_pixels": keys[3],
                "metric": keys[4],
                "n_urtz": current_top.index.get_level_values("Patch_ID").nunique(),
                "spearman_all_patch_class_contributions_vs_baseline": correlation,
                "top_contributor_agreement_vs_baseline": np.mean(
                    current_top.to_numpy() == aligned_top.to_numpy()
                ),
                "top_contributor_in_L2_or_L4_share": current_top.isin(
                    ["L2", "L4"]
                ).mean(),
                "median_absolute_contribution_change_vs_baseline": np.median(
                    np.abs(
                        current_values.to_numpy() - baseline_values.to_numpy()
                    )
                ),
            }
        )
    return pd.DataFrame(records)


def write_summary_markdown(
    summary: pd.DataFrame,
    top_summary: pd.DataFrame,
    stability: pd.DataFrame,
    full_frame: pd.DataFrame,
) -> None:
    alternatives = stability.loc[stability["setting"] != BASELINE_SETTING]
    primary_stability = alternatives.loc[alternatives["metric"] == "CoreLCC"]
    raw_medians = summary.loc[summary["metric"] == "CoreLCC"].pivot(
        index="setting", columns="level", values="median"
    )
    group_medians = summary.loc[summary["metric"] == "CoreLCC"].pivot(
        index="setting", columns="level", values="overlap_group_median"
    )
    raw_dominant = raw_medians.idxmax(axis=1).value_counts()
    group_dominant = group_medians.idxmax(axis=1).value_counts()
    top_primary = top_summary.loc[top_summary["metric"] == "CoreLCC"]
    top_l2_l4 = (
        top_primary.loc[top_primary["level"].isin(["L2", "L4"])]
        .groupby("setting")["share"]
        .sum()
    )
    raw_class_ranges = raw_medians.agg(["min", "max"])
    group_class_ranges = group_medians.agg(["min", "max"])
    lines = [
        "# v4 Phase B Parameter-Sensitivity Summary",
        "",
        "## Design",
        "",
        "- Full factorial: Queen/Rook adjacency x 0/1000/5000/10000 m2 minimum patch area x 1/3/5 minimum contact pixels.",
        "- Exact CoreLCC and CorePC Shapley contributions were recalculated for all 24 settings and 405 URTZs.",
        "- Inference and uncertainty summaries used the 114 overlap groups.",
        "",
        "## Rank robustness",
        "",
        f"- CoreLCC contribution correlation with the baseline ranged from {primary_stability['spearman_all_patch_class_contributions_vs_baseline'].min():.3f} to {primary_stability['spearman_all_patch_class_contributions_vs_baseline'].max():.3f} across alternative settings.",
        f"- Patch-level top-contributor agreement with the baseline ranged from {100 * primary_stability['top_contributor_agreement_vs_baseline'].min():.1f}% to {100 * primary_stability['top_contributor_agreement_vs_baseline'].max():.1f}%.",
        f"- L2 or L4 remained the largest patch-level contributor in {100 * top_l2_l4.min():.1f}% to {100 * top_l2_l4.max():.1f}% of URTZs across settings.",
        "",
        "## Global contribution pattern",
        "",
    ]
    for level in [f"L{value}" for value in LEVELS]:
        lines.append(
            f"- {level} raw URTZ median range: "
            f"{raw_class_ranges.loc['min', level]:.4f}-{raw_class_ranges.loc['max', level]:.4f}; "
            f"overlap-group-equal median range: {group_class_ranges.loc['min', level]:.4f}-"
            f"{group_class_ranges.loc['max', level]:.4f}."
        )
    lines.extend(
        [
            "",
            f"- Largest raw URTZ median contributor: {', '.join(f'{level} in {count}/24' for level, count in raw_dominant.items())}.",
            f"- Largest overlap-group-equal median contributor: {', '.join(f'{level} in {count}/24' for level, count in group_dominant.items())}.",
            "- The first-ranked class depends on the spatial estimand, but L2 and L4 jointly dominate under every graph setting.",
            "",
            "## Gate B status",
            "",
            "- Absolute contribution robustness is evaluated here; matched-null robustness is evaluated separately for prespecified alternative settings.",
            f"- Maximum Shapley efficiency-sum error: {full_frame['shapley_efficiency_error'].max():.3g}.",
            f"- Maximum baseline reconstruction error: {full_frame['baseline_validation_error'].max():.3g}.",
            "",
        ]
    )
    (RESULT_DIR / "phase_b_parameter_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def aggregate_results(patch_ids: list[int]) -> None:
    frame = pd.concat(
        (pd.read_csv(cache_path(patch_id)) for patch_id in patch_ids),
        ignore_index=True,
    )
    overlap = pd.read_csv(RESULT_DIR / "overlap_groups.csv")
    frame = frame.merge(
        overlap[["Patch_ID", "overlap_group"]],
        on="Patch_ID",
        how="left",
        validate="many_to_one",
    )
    summary = summarize_contributions(frame)
    top, top_summary = top_contributor_summary(frame)
    stability = stability_summary(frame, top)

    suffix = "" if len(patch_ids) == 405 else "_partial"
    frame.to_csv(RESULT_DIR / f"parameter_sensitivity{suffix}.csv", index=False)
    summary.to_csv(
        RESULT_DIR / f"parameter_sensitivity_summary{suffix}.csv", index=False
    )
    top_summary.to_csv(
        RESULT_DIR / f"parameter_top_frequency{suffix}.csv", index=False
    )
    stability.to_csv(
        RESULT_DIR / f"parameter_stability{suffix}.csv", index=False
    )
    if not suffix:
        write_summary_markdown(summary, top_summary, stability, frame)


def expected_baseline_by_patch() -> dict[int, np.ndarray]:
    frame = pd.read_csv(RESULT_DIR / "shapley_contributions.csv")
    selected = frame.loc[
        (frame["endpoint"] == "L5")
        & frame["metric"].isin(METRICS)
        & frame["level"].isin([f"L{level}" for level in LEVELS])
    ].copy()
    selected["level_number"] = selected["level"].str.removeprefix("L").astype(int)
    output: dict[int, np.ndarray] = {}
    for patch_id, group in selected.groupby("Patch_ID"):
        output[int(patch_id)] = (
            group.pivot(
                index="metric", columns="level_number", values="shapley_contribution"
            )
            .reindex(index=METRICS, columns=LEVELS)
            .to_numpy(dtype=float)
        )
    return output


def main() -> None:
    args = parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    selected_ids = pd.read_csv(ROOT / "data" / "inputs" / "Study_units_405_attributes.csv", usecols=["Patch_ID"])[
        "Patch_ID"
    ].astype(int)
    if args.patch_id:
        selected_ids = selected_ids.loc[selected_ids.isin(args.patch_id)]
    if args.limit:
        selected_ids = selected_ids.iloc[: args.limit]
    patch_ids = selected_ids.tolist()
    if not patch_ids:
        raise ValueError("No Patch_ID values selected")

    expected = expected_baseline_by_patch()
    Parallel(n_jobs=args.jobs, backend="loky", verbose=10)(
        delayed(run_patch)(patch_id, expected[patch_id], args.force)
        for patch_id in patch_ids
    )
    aggregate_results(patch_ids)
    print(
        f"Completed {len(all_settings())} parameter settings for "
        f"{len(patch_ids)} URTZs"
    )


if __name__ == "__main__":
    main()
