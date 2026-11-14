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
E3_CACHE_DIR = ROOT / "data" / "cache" / "null_model"
CACHE_DIR = ROOT / "data" / "cache" / "e9_interactions"

LEVELS = (2, 3, 4, 5)
PAIRS = tuple(
    (LEVELS[left], LEVELS[right])
    for left in range(len(LEVELS))
    for right in range(left + 1, len(LEVELS))
)
METRICS = ("CoreLCC", "CorePC")
ADJACENCY_RULES = ("queen", "rook")
MIN_PATCH_AREAS_M2 = (0.0, 1000.0, 5000.0, 10000.0)
MIN_CONTACT_PIXELS = (1, 3, 5)
BASELINE_SETTING = "queen_a1000_c1"
PRIMARY_MIN_PATCH_AREA_M2 = 1000.0
DEFAULT_REPLICATES = 499
RANDOM_SEED = 20260718
AREA_BINS_PER_OCTAVE = 8
MAX_CLASS_AREA_DEVIATION = 0.02
BOOTSTRAP_REPLICATES = 2000
ANALYSIS_VERSION = "E9A_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate exact Shapley pair interactions and matched nulls"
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


def setting_id(adjacency: str, min_area_m2: float, min_contact: int) -> str:
    return f"{adjacency}_a{int(min_area_m2)}_c{min_contact}"


def all_settings() -> list[tuple[str, float, int]]:
    return [
        (adjacency, min_area, min_contact)
        for adjacency in ADJACENCY_RULES
        for min_area in MIN_PATCH_AREAS_M2
        for min_contact in MIN_CONTACT_PIXELS
    ]


def cache_path(patch_id: int) -> Path:
    return CACHE_DIR / f"patch_{patch_id}_interactions.npz"


def cache_matches(path: Path, replicates: int) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            return bool(
                data["analysis_version"][0] == ANALYSIS_VERSION
                and int(data["replicates"][0]) == replicates
                and np.array_equal(data["levels"], np.asarray(LEVELS))
                and np.array_equal(data["pairs"], np.asarray(PAIRS))
                and len(data["settings"]) == len(all_settings())
                and data["null_interactions"].shape
                == (replicates, len(METRICS), len(PAIRS))
            )
    except (KeyError, OSError, ValueError):
        return False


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
    contacts = (
        graph["cardinal"] + graph["diagonal"]
        if adjacency == "queen"
        else graph["cardinal"]
    )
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
        if total_core_area <= 0:
            raise ValueError("A graph setting retained no L1 core area")
        shares = core_component_area / total_core_area
        values[0, subset_mask] = shares.max()
        values[1, subset_mask] = np.square(shares).sum()
    return values


def shapley_pair_interactions(values: np.ndarray) -> np.ndarray:
    member_count = len(LEVELS)
    interactions = np.zeros((len(METRICS), len(PAIRS)), dtype=np.float64)
    for pair_index, (left_level, right_level) in enumerate(PAIRS):
        left = LEVELS.index(left_level)
        right = LEVELS.index(right_level)
        left_bit = 1 << left
        right_bit = 1 << right
        excluded_bits = left_bit | right_bit
        for subset_mask in range(1 << member_count):
            if subset_mask & excluded_bits:
                continue
            subset_size = subset_mask.bit_count()
            weight = (
                factorial(subset_size)
                * factorial(member_count - subset_size - 2)
                / factorial(member_count - 1)
            )
            delta = (
                values[:, subset_mask | left_bit | right_bit]
                - values[:, subset_mask | left_bit]
                - values[:, subset_mask | right_bit]
                + values[:, subset_mask]
            )
            interactions[:, pair_index] += weight * delta
    return interactions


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


def run_patch(
    patch_id: int,
    expected_values: np.ndarray,
    replicates: int,
    force: bool,
) -> int:
    output_path = cache_path(patch_id)
    if not force and cache_matches(output_path, replicates):
        return patch_id

    graph = load_graph(patch_id)
    parameter_interactions = np.empty(
        (len(all_settings()), len(METRICS), len(PAIRS)), dtype=np.float64
    )
    observed_values = None
    observed_interactions = None
    baseline_parameter_error = np.nan
    for setting_index, (adjacency, min_area, min_contact) in enumerate(all_settings()):
        compact = compact_for_setting(graph, adjacency, min_area, min_contact)
        values = calculate_core_values(
            compact["level"], compact["area"], compact["edge_u"], compact["edge_v"]
        )
        interactions = shapley_pair_interactions(values)
        parameter_interactions[setting_index] = interactions
        if setting_id(adjacency, min_area, min_contact) == BASELINE_SETTING:
            observed_values = values
            observed_interactions = interactions

    if observed_values is None or observed_interactions is None:
        raise RuntimeError("Baseline setting was not evaluated")
    coalition_validation_error = float(np.max(np.abs(observed_values - expected_values)))
    if coalition_validation_error > 1e-10:
        raise ValueError(
            f"Patch {patch_id}: coalition validation error {coalition_validation_error:.3g}"
        )
    baseline_index = [
        setting_id(*setting) for setting in all_settings()
    ].index(BASELINE_SETTING)
    baseline_parameter_error = float(
        np.max(
            np.abs(
                parameter_interactions[baseline_index] - observed_interactions
            )
        )
    )

    baseline = compact_for_setting(graph, "queen", PRIMARY_MIN_PATCH_AREA_M2, 1)
    groups = area_strata(baseline["pixel_count"], baseline["level"])
    observed_class_area = np.bincount(
        baseline["level"], weights=baseline["area"], minlength=6
    )[2:6]
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, patch_id]))
    null_interactions = np.empty(
        (replicates, len(METRICS), len(PAIRS)), dtype=np.float64
    )
    area_deviation = np.empty((replicates, len(LEVELS)), dtype=np.float64)
    changed_share = np.empty(replicates, dtype=np.float64)
    attempts = np.empty(replicates, dtype=np.int32)
    for replicate in range(replicates):
        randomized, deviation, changed, attempt_count = randomized_level(
            baseline["level"],
            baseline["area"],
            groups,
            observed_class_area,
            rng,
        )
        null_values = calculate_core_values(
            randomized,
            baseline["area"],
            baseline["edge_u"],
            baseline["edge_v"],
        )
        null_interactions[replicate] = shapley_pair_interactions(null_values)
        area_deviation[replicate] = deviation
        changed_share[replicate] = changed
        attempts[replicate] = attempt_count

    e3_match_error = np.nan
    e3_attempts_match = False
    e3_path = E3_CACHE_DIR / f"patch_{patch_id}_null.npz"
    if e3_path.exists() and replicates == DEFAULT_REPLICATES:
        with np.load(e3_path) as e3:
            e3_match_error = float(
                max(
                    np.max(np.abs(area_deviation - e3["area_deviation"])),
                    np.max(np.abs(changed_share - e3["changed_share"])),
                )
            )
            e3_attempts_match = bool(np.array_equal(attempts, e3["attempts"]))

    settings = np.array([setting_id(*setting) for setting in all_settings()])
    temporary_path = output_path.with_name(f"{output_path.stem}_tmp.npz")
    np.savez_compressed(
        temporary_path,
        analysis_version=np.array([ANALYSIS_VERSION]),
        Patch_ID=np.array([patch_id], dtype=np.int32),
        replicates=np.array([replicates], dtype=np.int32),
        random_seed=np.array([RANDOM_SEED], dtype=np.int64),
        levels=np.asarray(LEVELS, dtype=np.int8),
        pairs=np.asarray(PAIRS, dtype=np.int8),
        metrics=np.asarray(METRICS),
        settings=settings,
        observed_values=observed_values,
        observed_interactions=observed_interactions,
        null_interactions=null_interactions,
        parameter_interactions=parameter_interactions,
        area_deviation=area_deviation,
        changed_share=changed_share,
        attempts=attempts,
        coalition_validation_error=np.array([coalition_validation_error]),
        baseline_parameter_error=np.array([baseline_parameter_error]),
        e3_match_error=np.array([e3_match_error]),
        e3_attempts_match=np.array([e3_attempts_match]),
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


def grouped_values(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    return np.asarray(
        [values[groups == group].mean() for group in np.unique(groups)], dtype=float
    )


def cluster_bootstrap_median_interval(
    group_values: np.ndarray, seed_offset: int
) -> tuple[float, float]:
    rng = np.random.default_rng(RANDOM_SEED + seed_offset)
    estimates = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for replicate in range(BOOTSTRAP_REPLICATES):
        sample = rng.choice(group_values, size=len(group_values), replace=True)
        estimates[replicate] = np.median(sample)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def load_arrays(
    patch_ids: list[int], replicates: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    observed = np.empty((len(patch_ids), len(METRICS), len(PAIRS)), dtype=float)
    null = np.empty(
        (len(patch_ids), replicates, len(METRICS), len(PAIRS)), dtype=float
    )
    parameter = np.empty(
        (len(patch_ids), len(all_settings()), len(METRICS), len(PAIRS)), dtype=float
    )
    qa_records: list[dict[str, float | int | bool]] = []
    for patch_index, patch_id in enumerate(patch_ids):
        with np.load(cache_path(patch_id)) as data:
            observed[patch_index] = data["observed_interactions"]
            null[patch_index] = data["null_interactions"]
            parameter[patch_index] = data["parameter_interactions"]
            qa_records.append(
                {
                    "Patch_ID": patch_id,
                    "replicates": replicates,
                    "max_coalition_validation_error": data[
                        "coalition_validation_error"
                    ][0],
                    "max_baseline_parameter_error": data[
                        "baseline_parameter_error"
                    ][0],
                    "e3_randomization_match_error": data["e3_match_error"][0],
                    "e3_attempts_exact_match": bool(data["e3_attempts_match"][0]),
                    "max_class_area_deviation": data["area_deviation"].max(),
                    "mean_changed_noncore_share": data["changed_share"].mean(),
                    "min_changed_noncore_share": data["changed_share"].min(),
                    "mean_attempts": data["attempts"].mean(),
                    "max_attempts": data["attempts"].max(),
                    "all_interactions_finite": bool(
                        np.isfinite(data["observed_interactions"]).all()
                        and np.isfinite(data["null_interactions"]).all()
                        and np.isfinite(data["parameter_interactions"]).all()
                    ),
                }
            )
    return observed, null, parameter, pd.DataFrame(qa_records)


def patch_summary(
    patch_ids: list[int], observed: np.ndarray, null: np.ndarray
) -> pd.DataFrame:
    records: list[dict[str, float | int | str | bool]] = []
    for patch_index, patch_id in enumerate(patch_ids):
        for metric_index, metric in enumerate(METRICS):
            for pair_index, pair in enumerate(PAIRS):
                observed_value = observed[patch_index, metric_index, pair_index]
                null_values = null[patch_index, :, metric_index, pair_index]
                null_center = np.median(null_values)
                p_two_sided = (
                    1
                    + np.sum(
                        np.abs(null_values - null_center)
                        >= abs(observed_value - null_center) - 1e-15
                    )
                ) / (1 + len(null_values))
                records.append(
                    {
                        "Patch_ID": patch_id,
                        "metric": metric,
                        "pair": f"L{pair[0]}+L{pair[1]}",
                        "level_i": f"L{pair[0]}",
                        "level_j": f"L{pair[1]}",
                        "observed_interaction": observed_value,
                        "null_mean": null_values.mean(),
                        "null_median": null_center,
                        "null_sd": null_values.std(ddof=1),
                        "null_q025": np.quantile(null_values, 0.025),
                        "null_q975": np.quantile(null_values, 0.975),
                        "observed_minus_null_mean": observed_value
                        - null_values.mean(),
                        "permutation_p_two_sided": p_two_sided,
                    }
                )
    frame = pd.DataFrame(records)
    frame["permutation_q_fdr"] = np.nan
    for _, indices in frame.groupby(["Patch_ID", "metric"]).groups.items():
        index = np.asarray(list(indices))
        frame.loc[index, "permutation_q_fdr"] = benjamini_hochberg(
            frame.loc[index, "permutation_p_two_sided"].to_numpy()
        )
    return frame


def parameter_summary(
    parameter: np.ndarray, overlap_group: np.ndarray
) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    for setting_index, (adjacency, min_area, min_contact) in enumerate(all_settings()):
        name = setting_id(adjacency, min_area, min_contact)
        for metric_index, metric in enumerate(METRICS):
            for pair_index, pair in enumerate(PAIRS):
                values = parameter[:, setting_index, metric_index, pair_index]
                group_means = grouped_values(values, overlap_group)
                records.append(
                    {
                        "setting": name,
                        "adjacency": adjacency,
                        "min_patch_area_m2": min_area,
                        "min_contact_pixels": min_contact,
                        "metric": metric,
                        "pair": f"L{pair[0]}+L{pair[1]}",
                        "raw_urtz_median_interaction": np.median(values),
                        "overlap_group_median_interaction": np.median(group_means),
                        "overlap_group_mean_interaction": np.mean(group_means),
                        "positive_group_share": np.mean(group_means > 0),
                        "negative_group_share": np.mean(group_means < 0),
                    }
                )
    return pd.DataFrame(records)


def global_summary(
    observed: np.ndarray,
    null: np.ndarray,
    parameter_frame: pd.DataFrame,
    overlap_group: np.ndarray,
) -> pd.DataFrame:
    unique_groups = np.unique(overlap_group)
    records: list[dict[str, float | int | str | bool]] = []
    for metric_index, metric in enumerate(METRICS):
        for pair_index, pair in enumerate(PAIRS):
            observed_values = observed[:, metric_index, pair_index]
            null_values = null[:, :, metric_index, pair_index]
            effect = observed_values - null_values.mean(axis=1)
            observed_group = grouped_values(observed_values, overlap_group)
            null_group = np.vstack(
                [
                    null_values[overlap_group == group].mean(axis=0)
                    for group in unique_groups
                ]
            )
            observed_statistic = np.median(observed_group)
            null_statistics = np.median(null_group, axis=0)
            null_center = np.median(null_statistics)
            p_two_sided = (
                1
                + np.sum(
                    np.abs(null_statistics - null_center)
                    >= abs(observed_statistic - null_center) - 1e-15
                )
            ) / (1 + null.shape[1])
            group_effect = grouped_values(effect, overlap_group)
            ci_low, ci_high = cluster_bootstrap_median_interval(
                group_effect, seed_offset=1000 * metric_index + 10 * pair_index
            )
            selected_parameter = parameter_frame.loc[
                (parameter_frame["metric"] == metric)
                & (parameter_frame["pair"] == f"L{pair[0]}+L{pair[1]}")
            ]
            baseline_interaction = float(
                selected_parameter.loc[
                    selected_parameter["setting"] == BASELINE_SETTING,
                    "overlap_group_median_interaction",
                ].iloc[0]
            )
            baseline_sign = int(np.sign(baseline_interaction))
            sign_consistent_count = int(
                np.sum(
                    np.sign(
                        selected_parameter["overlap_group_median_interaction"].to_numpy()
                    )
                    == baseline_sign
                )
            )
            records.append(
                {
                    "metric": metric,
                    "pair": f"L{pair[0]}+L{pair[1]}",
                    "level_i": f"L{pair[0]}",
                    "level_j": f"L{pair[1]}",
                    "n_urtz": len(observed_values),
                    "n_overlap_groups": len(unique_groups),
                    "observed_group_median_interaction": observed_statistic,
                    "null_group_median_mean": null_statistics.mean(),
                    "null_group_median_median": null_center,
                    "null_group_median_q025": np.quantile(null_statistics, 0.025),
                    "null_group_median_q975": np.quantile(null_statistics, 0.975),
                    "global_permutation_p_two_sided": p_two_sided,
                    "median_group_mean_effect": np.median(group_effect),
                    "effect_ci_low_overlap_bootstrap": ci_low,
                    "effect_ci_high_overlap_bootstrap": ci_high,
                    "raw_urtz_median_interaction": np.median(observed_values),
                    "raw_urtz_median_effect": np.median(effect),
                    "baseline_sign": baseline_sign,
                    "parameter_sign_consistent_count": sign_consistent_count,
                    "parameter_sign_consistent_share": sign_consistent_count
                    / len(all_settings()),
                }
            )
    frame = pd.DataFrame(records)
    frame["global_permutation_q_fdr"] = np.nan
    for metric, indices in frame.groupby("metric").groups.items():
        index = np.asarray(list(indices))
        frame.loc[index, "global_permutation_q_fdr"] = benjamini_hochberg(
            frame.loc[index, "global_permutation_p_two_sided"].to_numpy()
        )
    frame["fdr_gate"] = frame["global_permutation_q_fdr"] < 0.05
    frame["effect_ci_gate"] = (
        (frame["effect_ci_low_overlap_bootstrap"] > 0)
        | (frame["effect_ci_high_overlap_bootstrap"] < 0)
    )
    frame["parameter_sign_gate"] = frame["parameter_sign_consistent_count"] >= 18
    frame["robust_interaction"] = (
        frame["fdr_gate"] & frame["effect_ci_gate"] & frame["parameter_sign_gate"]
    )
    frame["interaction_direction"] = np.where(
        frame["median_group_mean_effect"] > 0,
        "synergy",
        np.where(frame["median_group_mean_effect"] < 0, "substitution", "zero"),
    )
    return frame


def write_summary(global_frame: pd.DataFrame, qa: pd.DataFrame) -> None:
    lines = [
        "# E9A Shapley Interaction Summary",
        "",
        "## Design",
        "",
        f"- {len(qa)} URTZs and {qa['replicates'].iloc[0]} matched permutations per URTZ_source_boundaries_427.",
        "- Primary endpoint: CorePC; CoreLCC is a sensitivity endpoint.",
        "- Inference used 114 overlap groups and six pairwise tests per metric.",
        "- Robustness additionally required sign agreement in at least 18 of 24 graph settings.",
        "",
        "## Results",
        "",
        "| Metric | Pair | Observed | Null center | Effect | 95% CI | q | Sign settings | Robust |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in global_frame.itertuples(index=False):
        lines.append(
            f"| {row.metric} | {row.pair} | {row.observed_group_median_interaction:.6f} | "
            f"{row.null_group_median_median:.6f} | {row.median_group_mean_effect:.6f} | "
            f"[{row.effect_ci_low_overlap_bootstrap:.6f}, {row.effect_ci_high_overlap_bootstrap:.6f}] | "
            f"{row.global_permutation_q_fdr:.3f} | {row.parameter_sign_consistent_count}/24 | "
            f"{bool(row.robust_interaction)} |"
        )
    robust = global_frame.loc[global_frame["robust_interaction"]]
    lines.extend(
        [
            "",
            "## Locked gate",
            "",
            (
                "- Robust interactions: "
                + ", ".join(
                    f"{row.metric} {row.pair} ({row.interaction_direction})"
                    for row in robust.itertuples(index=False)
                )
                if len(robust)
                else "- No pair passed all three pre-specified robustness gates."
            ),
            "",
            "## QA",
            "",
            f"- Maximum coalition validation error: {qa['max_coalition_validation_error'].max():.3g}.",
            f"- Maximum baseline parameter error: {qa['max_baseline_parameter_error'].max():.3g}.",
            f"- Maximum E3 randomization match error: {qa['e3_randomization_match_error'].max():.3g}.",
            f"- Maximum accepted class-area deviation: {100 * qa['max_class_area_deviation'].max():.3f}%.",
            "",
        ]
    )
    (RESULT_DIR / "e9_interaction_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def aggregate_results(patch_ids: list[int], replicates: int) -> None:
    observed, null, parameter, qa = load_arrays(patch_ids, replicates)
    overlap = pd.read_csv(RESULT_DIR / "overlap_groups.csv").set_index("Patch_ID")
    overlap_group = overlap.loc[patch_ids, "overlap_group"].to_numpy()
    patch_frame = patch_summary(patch_ids, observed, null)
    patch_frame["overlap_group"] = patch_frame["Patch_ID"].map(
        overlap["overlap_group"]
    )
    parameter_frame = parameter_summary(parameter, overlap_group)
    global_frame = global_summary(
        observed, null, parameter_frame, overlap_group
    )
    robustness = global_frame[
        [
            "metric",
            "pair",
            "global_permutation_q_fdr",
            "effect_ci_low_overlap_bootstrap",
            "effect_ci_high_overlap_bootstrap",
            "parameter_sign_consistent_count",
            "fdr_gate",
            "effect_ci_gate",
            "parameter_sign_gate",
            "interaction_direction",
            "robust_interaction",
        ]
    ].copy()
    suffix = "" if len(patch_ids) == 405 and replicates == DEFAULT_REPLICATES else "_partial"
    patch_frame.to_csv(
        RESULT_DIR / f"e9_interactions{suffix}.csv", index=False
    )
    parameter_frame.to_csv(
        RESULT_DIR / f"e9_interaction_parameter{suffix}.csv", index=False
    )
    global_frame.to_csv(
        RESULT_DIR / f"e9_interaction_global{suffix}.csv", index=False
    )
    robustness.to_csv(
        RESULT_DIR / f"e9_interaction_robustness{suffix}.csv", index=False
    )
    qa.to_csv(RESULT_DIR / f"e9_interaction_qa{suffix}.csv", index=False)
    if not suffix:
        write_summary(global_frame, qa)


def expected_coalition_values() -> dict[int, np.ndarray]:
    frame = pd.read_csv(
        RESULT_DIR / "core_reconnection.csv",
        usecols=["Patch_ID", "subset_mask", "CoreLCC", "CorePC"],
    )
    expected: dict[int, np.ndarray] = {}
    for patch_id, patch in frame.groupby("Patch_ID"):
        patch = patch.loc[patch["subset_mask"] < 16].sort_values("subset_mask")
        if not np.array_equal(patch["subset_mask"].to_numpy(), np.arange(16)):
            raise ValueError(f"Patch {patch_id}: incomplete coalition table")
        expected[int(patch_id)] = patch[["CoreLCC", "CorePC"]].to_numpy().T
    return expected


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
    expected = expected_coalition_values()
    Parallel(n_jobs=args.jobs, backend="loky", verbose=10)(
        delayed(run_patch)(patch_id, expected[patch_id], args.replicates, args.force)
        for patch_id in patch_ids
    )
    aggregate_results(patch_ids, args.replicates)
    print(
        f"Completed E9A for {len(patch_ids)} URTZs with "
        f"{args.replicates} matched permutations each"
    )


if __name__ == "__main__":
    main()
