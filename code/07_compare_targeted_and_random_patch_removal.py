from __future__ import annotations

import argparse
import os
from pathlib import Path

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data" / "results" / "core"
GRAPH_DIR = ROOT / "data" / "cache" / "graphs"
LEVERAGE_DIR = ROOT / "data" / "cache" / "node_leverage"
CACHE_DIR = ROOT / "data" / "cache" / "node_removal"

STRATEGIES = ("leverage_density", "absolute_leverage")
BUDGET_SHARES = (0.005, 0.01, 0.02, 0.05)
METRICS = ("CorePC", "CoreLCC")
DEFAULT_REPLICATES = 499
RANDOM_SEED = 20260718
AREA_BINS_PER_OCTAVE = 8
MAX_TOTAL_AREA_DEVIATION = 0.02
MAX_CLASS_AREA_DEVIATION = 0.10
LOSS_TOLERANCE = 1e-15
BOOTSTRAP_REPLICATES = 2000
ANALYSIS_VERSION = "E6_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare targeted and area-matched random node removal"
    )
    parser.add_argument(
        "--patch-id", type=int, action="append", help="Process selected Patch_ID values"
    )
    parser.add_argument("--limit", type=int, help="Process the first N selected patches")
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) - 1)),
        help="Number of parallel patch workers",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild patch caches")
    return parser.parse_args()


def cache_path(patch_id: int) -> Path:
    return CACHE_DIR / f"patch_{patch_id}_node_removal.npz"


def cache_matches(path: Path, replicates: int) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            return bool(
                data["analysis_version"][0] == ANALYSIS_VERSION
                and int(data["replicates"][0]) == replicates
                and np.array_equal(data["strategies"], np.array(STRATEGIES))
                and np.array_equal(data["budget_shares"], np.array(BUDGET_SHARES))
                and data["null_loss"].shape
                == (
                    len(STRATEGIES),
                    len(BUDGET_SHARES),
                    replicates,
                    len(METRICS),
                )
            )
    except (OSError, KeyError, ValueError):
        return False


def load_graph(patch_id: int) -> dict[str, np.ndarray | sparse.csr_matrix]:
    with np.load(GRAPH_DIR / f"patch_{patch_id}.npz") as data:
        original_level = data["node_level"]
        original_area = data["node_area_m2"]
        original_u = data["edge_u"]
        original_v = data["edge_v"]
        contacts = data["edge_cardinal_contacts"] + data["edge_diagonal_contacts"]
    retained = (original_area >= 1000.0) & (original_level <= 5)
    retained_indices = np.flatnonzero(retained)
    remap = np.full(len(original_level), -1, dtype=np.int32)
    remap[retained_indices] = np.arange(len(retained_indices), dtype=np.int32)
    retained_edge = retained[original_u] & retained[original_v] & (contacts >= 1)
    edge_u = remap[original_u[retained_edge]]
    edge_v = remap[original_v[retained_edge]]
    node_count = len(retained_indices)
    adjacency = sparse.coo_matrix(
        (
            np.ones(2 * len(edge_u), dtype=np.uint8),
            (np.concatenate([edge_u, edge_v]), np.concatenate([edge_v, edge_u])),
        ),
        shape=(node_count, node_count),
    ).tocsr()
    adjacency.sort_indices()
    return {
        "level": original_level[retained_indices].astype(np.uint8),
        "area": original_area[retained_indices].astype(np.float64),
        "adjacency": adjacency,
    }


def core_metrics_after_removal(
    adjacency: sparse.csr_matrix,
    level: np.ndarray,
    area: np.ndarray,
    removed_nodes: np.ndarray,
) -> np.ndarray:
    retained = np.ones(len(level), dtype=bool)
    retained[removed_nodes] = False
    retained_indices = np.flatnonzero(retained)
    subgraph = adjacency[retained_indices][:, retained_indices]
    component_count, labels = connected_components(
        subgraph, directed=False, return_labels=True
    )
    core = level[retained_indices] == 1
    component_core_area = np.bincount(
        labels[core],
        weights=area[retained_indices][core],
        minlength=component_count,
    )
    component_core_area = component_core_area[component_core_area > 0]
    shares = component_core_area / component_core_area.sum()
    return np.array([np.square(shares).sum(), shares.max()], dtype=float)


def target_order(
    strategy: str,
    loss: np.ndarray,
    density: np.ndarray,
    degree: np.ndarray,
    original_index: np.ndarray,
) -> np.ndarray:
    if strategy == "leverage_density":
        primary_score = density
    elif strategy == "absolute_leverage":
        primary_score = loss
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    order = np.lexsort((original_index, -degree, -loss, -primary_score))
    return order[loss[order] > LOSS_TOLERANCE]


def select_within_budget(
    order: np.ndarray,
    area: np.ndarray,
    budget_area: float,
    initial_selection: np.ndarray | None = None,
) -> np.ndarray:
    selected = (
        initial_selection.astype(np.int32).tolist()
        if initial_selection is not None
        else []
    )
    already_selected = np.zeros(len(area), dtype=bool)
    if selected:
        already_selected[selected] = True
    used_area = float(area[selected].sum()) if selected else 0.0
    for node in order:
        if already_selected[node]:
            continue
        node_area = area[node]
        if node_area <= budget_area - used_area + 1e-9:
            selected.append(int(node))
            already_selected[node] = True
            used_area += node_area
    if not selected:
        raise ValueError("No positive-leverage node fits the area budget")
    return np.asarray(selected, dtype=np.int32)


def matching_groups(
    level: np.ndarray,
    area_stratum: np.ndarray,
    target: np.ndarray,
) -> list[tuple[int, np.ndarray]]:
    groups: list[tuple[int, np.ndarray]] = []
    for class_level in np.unique(level[target]):
        class_target = target[level[target] == class_level]
        for stratum in np.unique(area_stratum[class_target]):
            count = int(np.sum(area_stratum[class_target] == stratum))
            pool = np.flatnonzero(
                (level == class_level) & (area_stratum == stratum)
            )
            groups.append((count, pool))
    return groups


def sample_matched_nodes(
    groups: list[tuple[int, np.ndarray]],
    level: np.ndarray,
    area: np.ndarray,
    target_area: float,
    target_class_area: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float, int]:
    for attempt in range(1, 10_001):
        sampled = np.concatenate(
            [rng.choice(pool, size=count, replace=False) for count, pool in groups]
        ).astype(np.int32)
        sampled_area = area[sampled].sum()
        total_deviation = abs(sampled_area - target_area) / target_area
        sampled_class_area = np.bincount(
            level[sampled], weights=area[sampled], minlength=6
        )[2:6]
        denominator = np.where(target_class_area > 0, target_class_area, 1.0)
        class_deviation = np.abs(sampled_class_area - target_class_area) / denominator
        class_deviation[target_class_area == 0] = 0.0
        max_class_deviation = float(class_deviation.max(initial=0.0))
        if (
            total_deviation <= MAX_TOTAL_AREA_DEVIATION
            and max_class_deviation <= MAX_CLASS_AREA_DEVIATION
        ):
            return sampled, total_deviation, max_class_deviation, attempt
    raise RuntimeError("Could not sample a matched random removal set")


def run_patch(patch_id: int, replicates: int, force: bool) -> int:
    output_path = cache_path(patch_id)
    if not force and cache_matches(output_path, replicates):
        return patch_id

    graph = load_graph(patch_id)
    with np.load(
        LEVERAGE_DIR / f"patch_{patch_id}_node_leverage.npz"
    ) as leverage:
        candidate_compact_index = leverage["compact_node_index"]
        candidate_original_index = leverage["original_node_index"]
        candidate_level = leverage["level"]
        candidate_area = leverage["area_m2"]
        candidate_degree = leverage["degree"]
        candidate_loss = leverage["CorePC_loss"]
        candidate_density = leverage["CorePC_loss_per_km2"]
        baseline = np.array(
            [leverage["baseline_CorePC"][0], leverage["baseline_CoreLCC"][0]]
        )

    if not np.array_equal(
        graph["level"][candidate_compact_index], candidate_level
    ):
        raise ValueError(f"Patch {patch_id}: candidate-node mapping mismatch")
    noncore_area = candidate_area.sum()
    area_stratum = np.floor(
        np.log2(candidate_area) * AREA_BINS_PER_OCTAVE
    ).astype(np.int32)
    target_mask = np.zeros(
        (len(STRATEGIES), len(BUDGET_SHARES), len(candidate_area)), dtype=bool
    )
    target_loss = np.empty(
        (len(STRATEGIES), len(BUDGET_SHARES), len(METRICS)), dtype=float
    )
    target_area = np.empty((len(STRATEGIES), len(BUDGET_SHARES)), dtype=float)
    target_count = np.empty(
        (len(STRATEGIES), len(BUDGET_SHARES)), dtype=np.int32
    )
    target_class_count = np.zeros(
        (len(STRATEGIES), len(BUDGET_SHARES), 4), dtype=np.int32
    )
    target_class_area = np.zeros(
        (len(STRATEGIES), len(BUDGET_SHARES), 4), dtype=float
    )
    null_loss = np.empty(
        (
            len(STRATEGIES),
            len(BUDGET_SHARES),
            replicates,
            len(METRICS),
        ),
        dtype=float,
    )
    null_total_area_deviation = np.empty(
        (len(STRATEGIES), len(BUDGET_SHARES), replicates), dtype=float
    )
    null_class_area_deviation = np.empty_like(null_total_area_deviation)
    null_attempts = np.empty(
        (len(STRATEGIES), len(BUDGET_SHARES), replicates), dtype=np.int32
    )

    for strategy_index, strategy in enumerate(STRATEGIES):
        order = target_order(
            strategy,
            candidate_loss,
            candidate_density,
            candidate_degree,
            candidate_original_index,
        )
        previous_target = np.empty(0, dtype=np.int32)
        for budget_index, budget_share in enumerate(BUDGET_SHARES):
            budget_area = noncore_area * budget_share
            target = select_within_budget(
                order, candidate_area, budget_area, previous_target
            )
            previous_target = target
            target_mask[strategy_index, budget_index, target] = True
            target_area[strategy_index, budget_index] = candidate_area[target].sum()
            target_count[strategy_index, budget_index] = len(target)
            for class_index, class_level in enumerate(range(2, 6)):
                selected_class = candidate_level[target] == class_level
                target_class_count[strategy_index, budget_index, class_index] = int(
                    selected_class.sum()
                )
                target_class_area[strategy_index, budget_index, class_index] = float(
                    candidate_area[target][selected_class].sum()
                )
            target_post = core_metrics_after_removal(
                graph["adjacency"],
                graph["level"],
                graph["area"],
                candidate_compact_index[target],
            )
            target_loss[strategy_index, budget_index] = np.maximum(
                baseline - target_post, 0.0
            )

            groups = matching_groups(candidate_level, area_stratum, target)
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [RANDOM_SEED, patch_id, strategy_index, budget_index]
                )
            )
            for replicate in range(replicates):
                sampled, total_deviation, class_deviation, attempts = (
                    sample_matched_nodes(
                        groups,
                        candidate_level,
                        candidate_area,
                        target_area[strategy_index, budget_index],
                        target_class_area[strategy_index, budget_index],
                        rng,
                    )
                )
                random_post = core_metrics_after_removal(
                    graph["adjacency"],
                    graph["level"],
                    graph["area"],
                    candidate_compact_index[sampled],
                )
                null_loss[strategy_index, budget_index, replicate] = np.maximum(
                    baseline - random_post, 0.0
                )
                null_total_area_deviation[
                    strategy_index, budget_index, replicate
                ] = total_deviation
                null_class_area_deviation[
                    strategy_index, budget_index, replicate
                ] = class_deviation
                null_attempts[strategy_index, budget_index, replicate] = attempts

    temporary_path = output_path.with_name(f"{output_path.stem}_tmp.npz")
    np.savez_compressed(
        temporary_path,
        analysis_version=np.array([ANALYSIS_VERSION]),
        Patch_ID=np.array([patch_id], dtype=np.int32),
        strategies=np.array(STRATEGIES),
        budget_shares=np.array(BUDGET_SHARES),
        metrics=np.array(METRICS),
        replicates=np.array([replicates], dtype=np.int32),
        candidate_level=candidate_level,
        candidate_area_m2=candidate_area,
        target_mask=target_mask,
        target_loss=target_loss,
        target_area_m2=target_area,
        target_count=target_count,
        target_class_count=target_class_count,
        target_class_area_m2=target_class_area,
        noncore_area_m2=np.array([noncore_area]),
        baseline_metrics=baseline,
        null_loss=null_loss,
        null_total_area_deviation=null_total_area_deviation,
        null_class_area_deviation=null_class_area_deviation,
        null_attempts=null_attempts,
    )
    temporary_path.replace(output_path)
    return patch_id


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty(len(ranked), dtype=float)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def cluster_bootstrap_interval(
    values: np.ndarray,
    overlap_group: np.ndarray,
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
        estimates[replicate] = np.median(sample)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def load_arrays(
    patch_ids: list[int], replicates: int
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    target = np.empty(
        (len(patch_ids), len(STRATEGIES), len(BUDGET_SHARES), len(METRICS)),
        dtype=float,
    )
    null = np.empty(
        (
            len(patch_ids),
            len(STRATEGIES),
            len(BUDGET_SHARES),
            replicates,
            len(METRICS),
        ),
        dtype=float,
    )
    selection_records: list[dict[str, float | int | str]] = []
    qa_records: list[dict[str, float | int | str]] = []
    for patch_index, patch_id in enumerate(patch_ids):
        with np.load(cache_path(patch_id)) as data:
            target[patch_index] = data["target_loss"]
            null[patch_index] = data["null_loss"]
            for strategy_index, strategy in enumerate(STRATEGIES):
                for budget_index, budget_share in enumerate(BUDGET_SHARES):
                    record: dict[str, float | int | str] = {
                        "Patch_ID": patch_id,
                        "strategy": strategy,
                        "budget_share": budget_share,
                        "budget_area_m2": data["noncore_area_m2"][0]
                        * budget_share,
                        "target_area_m2": data["target_area_m2"][
                            strategy_index, budget_index
                        ],
                        "budget_fill_share": data["target_area_m2"][
                            strategy_index, budget_index
                        ]
                        / (data["noncore_area_m2"][0] * budget_share),
                        "target_node_count": data["target_count"][
                            strategy_index, budget_index
                        ],
                    }
                    for class_index, class_level in enumerate(range(2, 6)):
                        record[f"L{class_level}_node_count"] = data[
                            "target_class_count"
                        ][strategy_index, budget_index, class_index]
                        record[f"L{class_level}_area_m2"] = data[
                            "target_class_area_m2"
                        ][strategy_index, budget_index, class_index]
                    selection_records.append(record)
                    qa_records.append(
                        {
                            "Patch_ID": patch_id,
                            "strategy": strategy,
                            "budget_share": budget_share,
                            "replicates": replicates,
                            "max_total_area_deviation": data[
                                "null_total_area_deviation"
                            ][strategy_index, budget_index].max(),
                            "max_class_area_deviation": data[
                                "null_class_area_deviation"
                            ][strategy_index, budget_index].max(),
                            "mean_attempts": data["null_attempts"][
                                strategy_index, budget_index
                            ].mean(),
                            "max_attempts": data["null_attempts"][
                                strategy_index, budget_index
                            ].max(),
                        }
                    )
    return target, null, pd.DataFrame(selection_records), pd.DataFrame(qa_records)


def patch_level_summary(
    patch_ids: list[int], target: np.ndarray, null: np.ndarray
) -> pd.DataFrame:
    records: list[dict[str, float | int | str | bool]] = []
    for patch_index, patch_id in enumerate(patch_ids):
        for strategy_index, strategy in enumerate(STRATEGIES):
            for budget_index, budget_share in enumerate(BUDGET_SHARES):
                for metric_index, metric in enumerate(METRICS):
                    target_value = target[
                        patch_index, strategy_index, budget_index, metric_index
                    ]
                    null_values = null[
                        patch_index,
                        strategy_index,
                        budget_index,
                        :,
                        metric_index,
                    ]
                    null_mean = null_values.mean()
                    p_upper = (
                        1 + np.sum(null_values >= target_value - 1e-15)
                    ) / (len(null_values) + 1)
                    records.append(
                        {
                            "Patch_ID": patch_id,
                            "strategy": strategy,
                            "budget_share": budget_share,
                            "metric": metric,
                            "target_loss": target_value,
                            "null_mean": null_mean,
                            "null_median": np.median(null_values),
                            "null_q025": np.quantile(null_values, 0.025),
                            "null_q975": np.quantile(null_values, 0.975),
                            "target_minus_null_mean": target_value - null_mean,
                            "target_to_null_median_ratio": (
                                target_value / np.median(null_values)
                                if np.median(null_values) > 1e-15
                                else np.inf if target_value > 1e-15 else np.nan
                            ),
                            "permutation_p_upper": p_upper,
                            "target_above_null_q975": target_value
                            > np.quantile(null_values, 0.975),
                        }
                    )
    frame = pd.DataFrame(records)
    frame["permutation_q_fdr"] = np.nan
    for _, indices in frame.groupby(["strategy", "budget_share", "metric"]).groups.items():
        index = np.asarray(list(indices))
        frame.loc[index, "permutation_q_fdr"] = benjamini_hochberg(
            frame.loc[index, "permutation_p_upper"].to_numpy()
        )
    return frame


def global_summary(
    target: np.ndarray,
    null: np.ndarray,
    overlap_group: np.ndarray,
) -> pd.DataFrame:
    unique_groups = np.unique(overlap_group)
    records: list[dict[str, float | int | str | bool]] = []
    for strategy_index, strategy in enumerate(STRATEGIES):
        for budget_index, budget_share in enumerate(BUDGET_SHARES):
            for metric_index, metric in enumerate(METRICS):
                target_values = target[:, strategy_index, budget_index, metric_index]
                null_values = null[
                    :, strategy_index, budget_index, :, metric_index
                ]
                null_patch_mean = null_values.mean(axis=1)
                effect = target_values - null_patch_mean
                raw_target_stat = np.median(target_values)
                raw_null_stat = np.median(null_values, axis=0)
                raw_p = (
                    1 + np.sum(raw_null_stat >= raw_target_stat - 1e-15)
                ) / (null_values.shape[1] + 1)

                target_group_mean = np.array(
                    [
                        target_values[overlap_group == group].mean()
                        for group in unique_groups
                    ]
                )
                null_group_mean = np.vstack(
                    [
                        null_values[overlap_group == group].mean(axis=0)
                        for group in unique_groups
                    ]
                )
                group_target_stat = np.median(target_group_mean)
                group_null_stat = np.median(null_group_mean, axis=0)
                group_p = (
                    1 + np.sum(group_null_stat >= group_target_stat - 1e-15)
                ) / (null_values.shape[1] + 1)
                effect_interval = cluster_bootstrap_interval(
                    effect,
                    overlap_group,
                    seed_offset=10_000 * strategy_index
                    + 1000 * budget_index
                    + metric_index,
                )
                records.append(
                    {
                        "strategy": strategy,
                        "budget_share": budget_share,
                        "metric": metric,
                        "n_urtz": len(target_values),
                        "n_overlap_groups": len(unique_groups),
                        "raw_target_median_loss": raw_target_stat,
                        "raw_null_stat_mean": raw_null_stat.mean(),
                        "raw_null_stat_q025": np.quantile(raw_null_stat, 0.025),
                        "raw_null_stat_q975": np.quantile(raw_null_stat, 0.975),
                        "raw_permutation_p_upper": raw_p,
                        "group_target_median_loss": group_target_stat,
                        "group_null_stat_mean": group_null_stat.mean(),
                        "group_null_stat_q025": np.quantile(group_null_stat, 0.025),
                        "group_null_stat_q975": np.quantile(group_null_stat, 0.975),
                        "group_permutation_p_upper": group_p,
                        "median_patch_effect": np.median(effect),
                        "median_group_mean_effect": np.median(
                            [
                                effect[overlap_group == group].mean()
                                for group in unique_groups
                            ]
                        ),
                        "paired_effect_ci_low": effect_interval[0],
                        "paired_effect_ci_high": effect_interval[1],
                        "share_patch_target_above_null_mean": np.mean(effect > 0),
                        "share_patch_target_above_null_q975": np.mean(
                            target_values > np.quantile(null_values, 0.975, axis=1)
                        ),
                    }
                )
    frame = pd.DataFrame(records)
    frame["raw_permutation_q_fdr"] = np.nan
    frame["group_permutation_q_fdr"] = np.nan
    for _, indices in frame.groupby("strategy").groups.items():
        index = np.asarray(list(indices))
        frame.loc[index, "raw_permutation_q_fdr"] = benjamini_hochberg(
            frame.loc[index, "raw_permutation_p_upper"].to_numpy()
        )
        frame.loc[index, "group_permutation_q_fdr"] = benjamini_hochberg(
            frame.loc[index, "group_permutation_p_upper"].to_numpy()
        )
    frame["strict_planning_signal"] = (
        (frame["raw_permutation_q_fdr"] <= 0.05)
        & (frame["group_permutation_q_fdr"] <= 0.05)
        & (frame["paired_effect_ci_low"] > 0)
        & (frame["share_patch_target_above_null_mean"] > 0.5)
    )
    return frame


def write_summary_markdown(
    global_frame: pd.DataFrame,
    selection: pd.DataFrame,
    qa: pd.DataFrame,
) -> None:
    primary = global_frame.loc[global_frame["metric"] == "CorePC"]
    lines = [
        "# v4 Phase C Node-Removal Summary",
        "",
        "## Design",
        "",
        "- Targeted removal used baseline exact single-node CorePC leverage per area; absolute leverage was a sensitivity strategy.",
        "- Budgets were 0.5%, 1%, 2%, and 5% of retained non-core area, with strictly nested targeted sets.",
        "- Each targeted set was compared with 499 random sets matched by class, node count, and narrow patch-area strata.",
        "",
        "## CorePC loss",
        "",
        "| Strategy | Budget | Target median | Null mean | Paired effect | Positive URTZs | > null 97.5% | Strict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.strategy} | {100 * row.budget_share:.1f}% | "
            f"{row.raw_target_median_loss:.4f} | {row.raw_null_stat_mean:.4f} | "
            f"{row.median_patch_effect:.4f} | "
            f"{100 * row.share_patch_target_above_null_mean:.1f}% | "
            f"{100 * row.share_patch_target_above_null_q975:.1f}% | "
            f"{'yes' if row.strict_planning_signal else 'no'} |"
        )
    primary_density = primary.loc[primary["strategy"] == "leverage_density"]
    density_selection = selection.loc[
        selection["strategy"] == "leverage_density"
    ]
    lines.extend(
        [
            "",
            "## Gate C conclusion",
            "",
            f"- Primary strategy strict support: {int(primary_density['strict_planning_signal'].sum())}/4 budgets.",
            f"- Median target-node count ranged from {density_selection.groupby('budget_share')['target_node_count'].median().min():.0f} to {density_selection.groupby('budget_share')['target_node_count'].median().max():.0f}.",
            f"- Median budget fill ranged from {100 * density_selection.groupby('budget_share')['budget_fill_share'].median().min():.1f}% to {100 * density_selection.groupby('budget_share')['budget_fill_share'].median().max():.1f}%.",
            "",
            "## QA",
            "",
            f"- Maximum random total-area deviation: {100 * qa['max_total_area_deviation'].max():.3f}%.",
            f"- Maximum random class-area deviation: {100 * qa['max_class_area_deviation'].max():.3f}%.",
            f"- Maximum matching attempts: {int(qa['max_attempts'].max())}.",
            "",
        ]
    )
    (RESULT_DIR / "phase_c_node_removal_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def aggregate_results(patch_ids: list[int], replicates: int) -> None:
    target, null, selection, qa = load_arrays(patch_ids, replicates)
    patch_frame = patch_level_summary(patch_ids, target, null)
    overlap = pd.read_csv(RESULT_DIR / "overlap_groups.csv").set_index("Patch_ID")
    overlap_group = overlap.loc[patch_ids, "overlap_group"].to_numpy()
    global_frame = global_summary(target, null, overlap_group)
    suffix = "" if len(patch_ids) == 405 and replicates == DEFAULT_REPLICATES else "_partial"
    selection.to_csv(
        RESULT_DIR / f"node_removal_selection{suffix}.csv", index=False
    )
    patch_frame.to_csv(RESULT_DIR / f"node_removal{suffix}.csv", index=False)
    global_frame.to_csv(
        RESULT_DIR / f"node_removal_global{suffix}.csv", index=False
    )
    qa.to_csv(RESULT_DIR / f"node_removal_qa{suffix}.csv", index=False)
    if not suffix:
        write_summary_markdown(global_frame, selection, qa)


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

    Parallel(n_jobs=args.jobs, backend="loky", verbose=10)(
        delayed(run_patch)(patch_id, args.replicates, args.force)
        for patch_id in patch_ids
    )
    aggregate_results(patch_ids, args.replicates)
    print(
        f"Completed node-removal scenarios for {len(patch_ids)} URTZs with "
        f"{args.replicates} matched random sets per scenario"
    )


if __name__ == "__main__":
    main()
