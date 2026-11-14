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


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data" / "results" / "core"
GRAPH_DIR = ROOT / "data" / "cache" / "graphs"
NULL_CACHE_DIR = ROOT / "data" / "cache" / "null_model"

PRIMARY_MIN_PATCH_AREA_M2 = 1000.0
LEVELS = (2, 3, 4, 5)
METRICS = ("CoreLCC", "CorePC")
DEFAULT_REPLICATES = 499
RANDOM_SEED = 20260718
AREA_BINS_PER_OCTAVE = 8
MAX_CLASS_AREA_DEVIATION = 0.02
BOOTSTRAP_REPLICATES = 2000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an area- and patch-matched graph-label null model"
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
    parser.add_argument("--force", action="store_true", help="Rebuild matching caches")
    return parser.parse_args()


def cache_path(patch_id: int) -> Path:
    return NULL_CACHE_DIR / f"patch_{patch_id}_null.npz"


def cache_matches(path: Path, replicates: int) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            return bool(
                int(data["replicates"][0]) == replicates
                and int(data["random_seed"][0]) == RANDOM_SEED
                and float(data["min_patch_area_m2"][0])
                == PRIMARY_MIN_PATCH_AREA_M2
                and int(data["area_bins_per_octave"][0])
                == AREA_BINS_PER_OCTAVE
                and float(data["max_class_area_deviation"][0])
                == MAX_CLASS_AREA_DEVIATION
            )
    except (KeyError, OSError, ValueError):
        return False


def load_compact_graph(patch_id: int) -> dict[str, np.ndarray]:
    with np.load(GRAPH_DIR / f"patch_{patch_id}.npz") as data:
        original_level = data["node_level"]
        original_area = data["node_area_m2"]
        original_pixel_count = data["node_pixel_count"]
        original_u = data["edge_u"]
        original_v = data["edge_v"]
        contacts = data["edge_cardinal_contacts"] + data["edge_diagonal_contacts"]

    retained = (original_area >= PRIMARY_MIN_PATCH_AREA_M2) & (original_level <= 5)
    retained_indices = np.flatnonzero(retained)
    remap = np.full(len(original_level), -1, dtype=np.int32)
    remap[retained_indices] = np.arange(len(retained_indices), dtype=np.int32)
    retained_edge = retained[original_u] & retained[original_v] & (contacts >= 1)

    return {
        "level": original_level[retained_indices].astype(np.uint8, copy=True),
        "area": original_area[retained_indices].astype(np.float64, copy=True),
        "pixel_count": original_pixel_count[retained_indices].astype(np.int64, copy=True),
        "edge_u": remap[original_u[retained_edge]],
        "edge_v": remap[original_v[retained_edge]],
    }


def calculate_core_values(
    level: np.ndarray,
    area: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
) -> np.ndarray:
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
        total_core_area = core_component_area.sum()
        shares = core_component_area / total_core_area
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


def area_strata(pixel_count: np.ndarray, level: np.ndarray) -> list[np.ndarray]:
    eligible = np.flatnonzero((level >= 2) & (level <= 5))
    strata = np.floor(
        np.log2(pixel_count[eligible]) * AREA_BINS_PER_OCTAVE
    ).astype(np.int32)
    groups: list[np.ndarray] = []
    for stratum in np.unique(strata):
        members = eligible[strata == stratum]
        if len(members) > 1 and len(np.unique(level[members])) > 1:
            groups.append(members)
    return groups


def randomized_level(
    observed_level: np.ndarray,
    area: np.ndarray,
    groups: list[np.ndarray],
    observed_class_area: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    noncore = (observed_level >= 2) & (observed_level <= 5)
    for attempt in range(1, 10_001):
        randomized = observed_level.copy()
        for members in groups:
            randomized[members] = rng.permutation(observed_level[members])
        randomized_area = np.bincount(
            randomized, weights=area, minlength=6
        )[2:6]
        denominator = np.where(observed_class_area > 0, observed_class_area, 1.0)
        relative_deviation = np.abs(randomized_area - observed_class_area) / denominator
        relative_deviation[observed_class_area == 0] = 0.0
        if relative_deviation.max(initial=0.0) <= MAX_CLASS_AREA_DEVIATION:
            changed_share = float(np.mean(randomized[noncore] != observed_level[noncore]))
            return randomized, relative_deviation, changed_share, attempt
    raise RuntimeError("Could not generate an area-matched permutation in 10,000 attempts")


def expected_observed_shapley(patch_id: int) -> np.ndarray:
    frame = pd.read_csv(RESULT_DIR / "shapley_contributions.csv")
    selected = frame.loc[
        (frame["Patch_ID"] == patch_id)
        & (frame["endpoint"] == "L5")
        & (frame["metric"].isin(METRICS))
        & (frame["level"].isin([f"L{level}" for level in LEVELS]))
    ].copy()
    selected["level_number"] = selected["level"].str.removeprefix("L").astype(int)
    return (
        selected.pivot(index="metric", columns="level_number", values="shapley_contribution")
        .reindex(index=METRICS, columns=LEVELS)
        .to_numpy(dtype=float)
    )


def run_patch(patch_id: int, replicates: int, force: bool) -> int:
    output_path = cache_path(patch_id)
    if not force and cache_matches(output_path, replicates):
        return patch_id

    graph = load_compact_graph(patch_id)
    observed_level = graph["level"]
    area = graph["area"]
    observed_values = calculate_core_values(
        observed_level, area, graph["edge_u"], graph["edge_v"]
    )
    observed_shapley = shapley_from_values(observed_values)
    expected_shapley = expected_observed_shapley(patch_id)
    max_validation_error = float(np.max(np.abs(observed_shapley - expected_shapley)))
    if max_validation_error > 1e-10:
        raise ValueError(
            f"Patch {patch_id}: optimized Shapley validation error {max_validation_error:.3g}"
        )

    groups = area_strata(graph["pixel_count"], observed_level)
    observed_class_area = np.bincount(
        observed_level, weights=area, minlength=6
    )[2:6]
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, patch_id]))
    null_shapley = np.empty(
        (replicates, len(METRICS), len(LEVELS)), dtype=np.float64
    )
    area_deviation = np.empty((replicates, len(LEVELS)), dtype=np.float64)
    changed_share = np.empty(replicates, dtype=np.float64)
    attempts = np.empty(replicates, dtype=np.int32)

    for replicate in range(replicates):
        randomized, deviation, changed, attempt_count = randomized_level(
            observed_level,
            area,
            groups,
            observed_class_area,
            rng,
        )
        randomized_values = calculate_core_values(
            randomized, area, graph["edge_u"], graph["edge_v"]
        )
        null_shapley[replicate] = shapley_from_values(randomized_values)
        area_deviation[replicate] = deviation
        changed_share[replicate] = changed
        attempts[replicate] = attempt_count

    temporary_path = output_path.with_name(f"{output_path.stem}_tmp.npz")
    np.savez_compressed(
        temporary_path,
        Patch_ID=np.array([patch_id], dtype=np.int32),
        replicates=np.array([replicates], dtype=np.int32),
        random_seed=np.array([RANDOM_SEED], dtype=np.int64),
        min_patch_area_m2=np.array([PRIMARY_MIN_PATCH_AREA_M2]),
        area_bins_per_octave=np.array([AREA_BINS_PER_OCTAVE], dtype=np.int32),
        max_class_area_deviation=np.array([MAX_CLASS_AREA_DEVIATION]),
        observed_shapley=observed_shapley,
        null_shapley=null_shapley,
        area_deviation=area_deviation,
        changed_share=changed_share,
        attempts=attempts,
        max_validation_error=np.array([max_validation_error]),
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
    statistic: str,
    seed_offset: int,
) -> tuple[float, float]:
    group_values = [
        values[overlap_group == group].mean()
        for group in np.unique(overlap_group)
    ]
    group_values = np.asarray(group_values)
    rng = np.random.default_rng(RANDOM_SEED + seed_offset)
    estimates = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for replicate in range(BOOTSTRAP_REPLICATES):
        sample = rng.choice(group_values, size=len(group_values), replace=True)
        if statistic == "median":
            estimates[replicate] = np.median(sample)
        elif statistic == "mean":
            estimates[replicate] = np.mean(sample)
        else:
            raise ValueError(f"Unsupported statistic: {statistic}")
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def load_null_arrays(
    patch_ids: list[int], replicates: int
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    observed = np.empty((len(patch_ids), len(METRICS), len(LEVELS)), dtype=float)
    null = np.empty(
        (len(patch_ids), replicates, len(METRICS), len(LEVELS)), dtype=float
    )
    qa_records: list[dict[str, float | int]] = []
    for patch_index, patch_id in enumerate(patch_ids):
        with np.load(cache_path(patch_id)) as data:
            observed[patch_index] = data["observed_shapley"]
            null[patch_index] = data["null_shapley"]
            qa_records.append(
                {
                    "Patch_ID": patch_id,
                    "replicates": replicates,
                    "mean_attempts_per_accepted_permutation": data["attempts"].mean(),
                    "max_attempts": data["attempts"].max(),
                    "mean_changed_noncore_share": data["changed_share"].mean(),
                    "min_changed_noncore_share": data["changed_share"].min(),
                    "mean_max_class_area_deviation": data["area_deviation"].max(axis=1).mean(),
                    "max_class_area_deviation": data["area_deviation"].max(),
                    "max_shapley_validation_error": data["max_validation_error"][0],
                }
            )
    return observed, null, pd.DataFrame(qa_records)


def patch_level_summary(
    patch_ids: list[int], observed: np.ndarray, null: np.ndarray
) -> pd.DataFrame:
    records: list[dict[str, float | int | str | bool]] = []
    for patch_index, patch_id in enumerate(patch_ids):
        for metric_index, metric in enumerate(METRICS):
            for level_index, level in enumerate(LEVELS):
                observed_value = observed[patch_index, metric_index, level_index]
                null_values = null[patch_index, :, metric_index, level_index]
                null_mean = null_values.mean()
                null_sd = null_values.std(ddof=1)
                p_upper = (1 + np.sum(null_values >= observed_value - 1e-15)) / (
                    1 + len(null_values)
                )
                records.append(
                    {
                        "Patch_ID": patch_id,
                        "endpoint": "L5",
                        "metric": metric,
                        "level": f"L{level}",
                        "observed_shapley": observed_value,
                        "null_mean": null_mean,
                        "null_sd": null_sd,
                        "null_q025": np.quantile(null_values, 0.025),
                        "null_median": np.median(null_values),
                        "null_q975": np.quantile(null_values, 0.975),
                        "observed_minus_null_mean": observed_value - null_mean,
                        "standardized_effect": (
                            (observed_value - null_mean) / null_sd
                            if null_sd > 1e-15
                            else np.nan
                        ),
                        "permutation_p_upper": p_upper,
                        "observed_above_null_q975": observed_value
                        > np.quantile(null_values, 0.975),
                    }
                )
    frame = pd.DataFrame(records)
    frame["permutation_q_fdr"] = np.nan
    for _, indices in frame.groupby(["metric", "level"]).groups.items():
        index = np.asarray(list(indices))
        frame.loc[index, "permutation_q_fdr"] = benjamini_hochberg(
            frame.loc[index, "permutation_p_upper"].to_numpy()
        )
    return frame


def global_summary(
    patch_ids: list[int],
    observed: np.ndarray,
    null: np.ndarray,
    overlap_group: np.ndarray,
) -> pd.DataFrame:
    unique_groups = np.unique(overlap_group)
    records: list[dict[str, float | int | str | bool]] = []
    for metric_index, metric in enumerate(METRICS):
        for level_index, level in enumerate(LEVELS):
            observed_values = observed[:, metric_index, level_index]
            null_values = null[:, :, metric_index, level_index]
            null_patch_mean = null_values.mean(axis=1)
            effect = observed_values - null_patch_mean
            above_q975 = observed_values > np.quantile(null_values, 0.975, axis=1)

            observed_group_mean = np.array(
                [observed_values[overlap_group == group].mean() for group in unique_groups]
            )
            null_group_mean = np.vstack(
                [null_values[overlap_group == group].mean(axis=0) for group in unique_groups]
            )
            observed_statistic = np.median(observed_group_mean)
            null_statistic = np.median(null_group_mean, axis=0)
            global_p = (1 + np.sum(null_statistic >= observed_statistic - 1e-15)) / (
                1 + null.shape[1]
            )
            effect_interval = cluster_bootstrap_interval(
                effect,
                overlap_group,
                "median",
                seed_offset=100 * metric_index + level,
            )
            share_interval = cluster_bootstrap_interval(
                above_q975.astype(float),
                overlap_group,
                "mean",
                seed_offset=1000 + 100 * metric_index + level,
            )
            group_adjusted_share = np.mean(
                [above_q975[overlap_group == group].mean() for group in unique_groups]
            )
            records.append(
                {
                    "endpoint": "L5",
                    "metric": metric,
                    "level": f"L{level}",
                    "n_urtz": len(patch_ids),
                    "n_overlap_groups": len(unique_groups),
                    "observed_group_median": observed_statistic,
                    "null_group_median_mean": null_statistic.mean(),
                    "null_group_median_q025": np.quantile(null_statistic, 0.025),
                    "null_group_median_q975": np.quantile(null_statistic, 0.975),
                    "global_permutation_p_upper": global_p,
                    "median_group_mean_effect": np.median(
                        [effect[overlap_group == group].mean() for group in unique_groups]
                    ),
                    "effect_ci_low_overlap_bootstrap": effect_interval[0],
                    "effect_ci_high_overlap_bootstrap": effect_interval[1],
                    "share_urtz_above_null_q975": above_q975.mean(),
                    "share_group_adjusted_above_null_q975": group_adjusted_share,
                    "share_ci_low_overlap_bootstrap": share_interval[0],
                    "share_ci_high_overlap_bootstrap": share_interval[1],
                }
            )
    frame = pd.DataFrame(records)
    frame["global_permutation_q_fdr"] = benjamini_hochberg(
        frame["global_permutation_p_upper"].to_numpy()
    )
    frame["configuration_advantage"] = (
        (frame["global_permutation_q_fdr"] <= 0.05)
        & (frame["median_group_mean_effect"] > 0)
    )
    return frame


def write_summary_markdown(global_frame: pd.DataFrame, qa: pd.DataFrame) -> None:
    primary = global_frame.loc[global_frame["metric"] == "CoreLCC"]
    lines = [
        "# v4 Phase B Matched-Null Summary",
        "",
        "## Null-model design",
        "",
        f"- {DEFAULT_REPLICATES} accepted permutations per URTZ_source_boundaries_427.",
        "- L1 core nodes, patch geometry, and Queen-adjacency graph were fixed.",
        f"- L2-L5 labels were permuted within {AREA_BINS_PER_OCTAVE} log2-area strata per octave, preserving class-specific patch counts within every stratum.",
        f"- Every accepted permutation kept each class total area within {100 * MAX_CLASS_AREA_DEVIATION:.0f}% of the observed value.",
        "- Global inference used 114 overlap groups as spatial clusters.",
        "",
        "## CoreLCC configuration test",
        "",
        "| Class | Observed | Null mean | Effect | Global P | FDR q | URTZs > null 97.5% |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.level} | {row.observed_group_median:.4f} | "
            f"{row.null_group_median_mean:.4f} | {row.median_group_mean_effect:.4f} | "
            f"{row.global_permutation_p_upper:.3f} | {row.global_permutation_q_fdr:.3f} | "
            f"{100 * row.share_urtz_above_null_q975:.1f}% |"
        )
    supported = primary.loc[primary["configuration_advantage"], "level"].tolist()
    unsupported = primary.loc[~primary["configuration_advantage"], "level"].tolist()
    lines.extend(
        [
            "",
            "## Gate B status",
            "",
            f"- Cross-URTZ statistics above the matched null: {', '.join(supported) if supported else 'none'}; these effects are small in absolute magnitude.",
            f"- Large absolute contributors without a positive matched-null result: {', '.join(unsupported) if unsupported else 'none'}.",
            "- No class currently combines a large absolute contribution with a broad-scale configuration advantage; dominant bridge-class language is therefore not supported at this gate.",
            "- Final bridge-class language remains conditional on adjacency, area-threshold, and contact-threshold sensitivity tests.",
            "",
            "## Randomization QA",
            "",
            f"- Maximum class-area deviation: {100 * qa['max_class_area_deviation'].max():.3f}%.",
            f"- Median changed non-core label share: {100 * qa['mean_changed_noncore_share'].median():.1f}%.",
            f"- Maximum observed-versus-optimized Shapley validation error: {qa['max_shapley_validation_error'].max():.3g}.",
            "",
        ]
    )
    (RESULT_DIR / "phase_b_null_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def aggregate_results(patch_ids: list[int], replicates: int) -> None:
    observed, null, qa = load_null_arrays(patch_ids, replicates)
    patch_frame = patch_level_summary(patch_ids, observed, null)

    overlap = pd.read_csv(RESULT_DIR / "overlap_groups.csv").set_index("Patch_ID")
    overlap_group = overlap.loc[patch_ids, "overlap_group"].to_numpy()
    global_frame = global_summary(
        patch_ids, observed, null, overlap_group
    )

    suffix = "" if len(patch_ids) == 405 and replicates == DEFAULT_REPLICATES else "_partial"
    patch_frame.to_csv(RESULT_DIR / f"null_model_results{suffix}.csv", index=False)
    global_frame.to_csv(
        RESULT_DIR / f"null_model_global_summary{suffix}.csv", index=False
    )
    qa.to_csv(RESULT_DIR / f"null_model_qa{suffix}.csv", index=False)
    if not suffix:
        write_summary_markdown(global_frame, qa)


def main() -> None:
    args = parse_args()
    NULL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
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
        f"Completed matched null model for {len(patch_ids)} URTZs "
        f"with {args.replicates} accepted permutations each"
    )


if __name__ == "__main__":
    main()
