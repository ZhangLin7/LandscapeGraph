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
E9_CACHE_DIR = ROOT / "data" / "cache" / "e9_interactions"
CACHE_DIR = ROOT / "data" / "cache" / "e10_mechanism"

LEVELS = (2, 3, 4, 5)
PAIRS = tuple(
    (LEVELS[left], LEVELS[right])
    for left in range(len(LEVELS))
    for right in range(left + 1, len(LEVELS))
)
PAIR_NAMES = tuple(f"L{left}+L{right}" for left, right in PAIRS)
PRIMARY_PAIRS = ("L2+L4", "L2+L5")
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
NEGATIVE_TOLERANCE = 1e-12
VALIDATION_TOLERANCE = 1e-10
ANALYSIS_VERSION = "E10_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decompose CorePC Shapley interactions into duplicate and emergent reconnection"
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


def settings_array() -> np.ndarray:
    return np.asarray([setting_id(*setting) for setting in all_settings()])


def cache_path(patch_id: int) -> Path:
    return CACHE_DIR / f"patch_{patch_id}_mechanism.npz"


def cache_matches(path: Path, replicates: int) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            return bool(
                data["analysis_version"][0] == ANALYSIS_VERSION
                and int(data["replicates"][0]) == replicates
                and np.array_equal(data["pairs"], np.asarray(PAIRS))
                and np.array_equal(data["settings"], settings_array())
                and data["null_duplicate"].shape
                == (replicates, len(PAIRS))
                and data["parameter_duplicate"].shape
                == (len(all_settings()), len(PAIRS))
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


def coalition_partitions(
    level: np.ndarray,
    area: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    core = level == 1
    core_area = area[core].astype(np.float64, copy=False)
    total_core_area = float(core_area.sum())
    if total_core_area <= 0:
        raise ValueError("A graph setting retained no L1 core area")
    node_bit = np.zeros(len(level), dtype=np.uint8)
    noncore = ~core
    node_bit[noncore] = np.left_shift(1, level[noncore] - 2).astype(np.uint8)
    values = np.empty(1 << len(LEVELS), dtype=np.float64)
    core_labels = np.empty((1 << len(LEVELS), int(core.sum())), dtype=np.int32)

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
            _, labels = connected_components(
                adjacency, directed=False, return_labels=True
            )
        else:
            labels = np.arange(len(included_indices), dtype=np.int32)
        included_core = core[included_indices]
        raw_core_labels = labels[included_core]
        _, relabelled = np.unique(raw_core_labels, return_inverse=True)
        relabelled = relabelled.astype(np.int32, copy=False)
        core_labels[subset_mask] = relabelled
        component_core_area = np.bincount(relabelled, weights=core_area)
        values[subset_mask] = np.square(
            component_core_area / total_core_area
        ).sum()
    return values, core_labels, core_area


def meet_corepc(
    left_labels: np.ndarray,
    right_labels: np.ndarray,
    core_area: np.ndarray,
) -> float:
    multiplier = int(right_labels.max(initial=0)) + 1
    code = left_labels.astype(np.int64) * multiplier + right_labels
    _, inverse = np.unique(code, return_inverse=True)
    component_area = np.bincount(inverse, weights=core_area)
    total_core_area = float(core_area.sum())
    return float(np.square(component_area / total_core_area).sum())


def decompose_interactions(
    values: np.ndarray,
    core_labels: np.ndarray,
    core_area: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    duplicate = np.zeros(len(PAIRS), dtype=np.float64)
    emergent = np.zeros(len(PAIRS), dtype=np.float64)
    max_negative_residual = 0.0
    member_count = len(LEVELS)
    for pair_index, (left_level, right_level) in enumerate(PAIRS):
        left_index = LEVELS.index(left_level)
        right_index = LEVELS.index(right_level)
        left_bit = 1 << left_index
        right_bit = 1 << right_index
        excluded = left_bit | right_bit
        for subset in range(1 << member_count):
            if subset & excluded:
                continue
            subset_size = subset.bit_count()
            weight = (
                factorial(subset_size)
                * factorial(member_count - subset_size - 2)
                / factorial(member_count - 1)
            )
            left_subset = subset | left_bit
            right_subset = subset | right_bit
            joint_subset = subset | excluded
            meet_value = meet_corepc(
                core_labels[left_subset], core_labels[right_subset], core_area
            )
            duplicate_value = meet_value - values[subset]
            emergent_value = (
                values[joint_subset]
                - values[left_subset]
                - values[right_subset]
                + meet_value
            )
            max_negative_residual = max(
                max_negative_residual,
                max(0.0, -duplicate_value),
                max(0.0, -emergent_value),
            )
            if duplicate_value < -NEGATIVE_TOLERANCE:
                raise ValueError(
                    f"Duplicate mass below tolerance: {duplicate_value:.3g}"
                )
            if emergent_value < -NEGATIVE_TOLERANCE:
                raise ValueError(
                    f"Emergent mass below tolerance: {emergent_value:.3g}"
                )
            duplicate[pair_index] += weight * max(duplicate_value, 0.0)
            emergent[pair_index] += weight * max(emergent_value, 0.0)
    return duplicate, emergent, max_negative_residual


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


def run_patch(patch_id: int, replicates: int, force: bool) -> int:
    output_path = cache_path(patch_id)
    if not force and cache_matches(output_path, replicates):
        return patch_id

    e9_path = E9_CACHE_DIR / f"patch_{patch_id}_interactions.npz"
    with np.load(e9_path) as e9:
        e9_settings = e9["settings"].copy()
        expected_observed_values = e9["observed_values"][1].copy()
        expected_observed_interaction = e9["observed_interactions"][1].copy()
        expected_null_interaction = e9["null_interactions"][:replicates, 1].copy()
        expected_parameter_interaction = e9["parameter_interactions"][:, 1].copy()
        expected_area_deviation = e9["area_deviation"][:replicates].copy()
        expected_changed_share = e9["changed_share"][:replicates].copy()
        expected_attempts = e9["attempts"][:replicates].copy()
    if not np.array_equal(e9_settings, settings_array()):
        raise ValueError(f"Patch {patch_id}: E9 setting order mismatch")
    if replicates > len(expected_null_interaction):
        raise ValueError("Requested replicates exceed the E9A cache")

    graph = load_graph(patch_id)
    parameter_duplicate = np.empty(
        (len(all_settings()), len(PAIRS)), dtype=np.float64
    )
    parameter_emergent = np.empty_like(parameter_duplicate)
    max_negative_residual = 0.0
    observed_values = None
    observed_duplicate = None
    observed_emergent = None
    baseline_parameter_error = np.nan

    for setting_index, setting in enumerate(all_settings()):
        compact = compact_for_setting(graph, *setting)
        values, labels, core_area = coalition_partitions(
            compact["level"],
            compact["area"],
            compact["edge_u"],
            compact["edge_v"],
        )
        duplicate, emergent, negative_residual = decompose_interactions(
            values, labels, core_area
        )
        max_negative_residual = max(max_negative_residual, negative_residual)
        parameter_duplicate[setting_index] = duplicate
        parameter_emergent[setting_index] = emergent
        if setting_id(*setting) == BASELINE_SETTING:
            observed_values = values
            observed_duplicate = duplicate
            observed_emergent = emergent

    if observed_values is None or observed_duplicate is None or observed_emergent is None:
        raise RuntimeError("Baseline setting was not evaluated")
    coalition_validation_error = float(
        np.max(np.abs(observed_values - expected_observed_values))
    )
    observed_closure_error = float(
        np.max(
            np.abs(
                observed_emergent
                - observed_duplicate
                - expected_observed_interaction
            )
        )
    )
    parameter_closure_error = float(
        np.max(
            np.abs(
                parameter_emergent
                - parameter_duplicate
                - expected_parameter_interaction
            )
        )
    )
    baseline_index = list(settings_array()).index(BASELINE_SETTING)
    baseline_parameter_error = float(
        max(
            np.max(
                np.abs(parameter_duplicate[baseline_index] - observed_duplicate)
            ),
            np.max(
                np.abs(parameter_emergent[baseline_index] - observed_emergent)
            ),
        )
    )
    if max(
        coalition_validation_error,
        observed_closure_error,
        parameter_closure_error,
        baseline_parameter_error,
    ) > VALIDATION_TOLERANCE:
        raise ValueError(
            f"Patch {patch_id}: observed/parameter closure validation failed"
        )

    baseline = compact_for_setting(graph, "queen", PRIMARY_MIN_PATCH_AREA_M2, 1)
    groups = area_strata(baseline["pixel_count"], baseline["level"])
    observed_class_area = np.bincount(
        baseline["level"], weights=baseline["area"], minlength=6
    )[2:6]
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, patch_id]))
    null_duplicate = np.empty((replicates, len(PAIRS)), dtype=np.float64)
    null_emergent = np.empty_like(null_duplicate)
    area_deviation = np.empty((replicates, len(LEVELS)), dtype=np.float64)
    changed_share = np.empty(replicates, dtype=np.float64)
    attempts = np.empty(replicates, dtype=np.int32)
    null_closure_error = 0.0

    for replicate in range(replicates):
        randomized, deviation, changed, attempt_count = randomized_level(
            baseline["level"],
            baseline["area"],
            groups,
            observed_class_area,
            rng,
        )
        values, labels, core_area = coalition_partitions(
            randomized,
            baseline["area"],
            baseline["edge_u"],
            baseline["edge_v"],
        )
        duplicate, emergent, negative_residual = decompose_interactions(
            values, labels, core_area
        )
        max_negative_residual = max(max_negative_residual, negative_residual)
        null_duplicate[replicate] = duplicate
        null_emergent[replicate] = emergent
        null_closure_error = max(
            null_closure_error,
            float(
                np.max(
                    np.abs(
                        emergent
                        - duplicate
                        - expected_null_interaction[replicate]
                    )
                )
            ),
        )
        area_deviation[replicate] = deviation
        changed_share[replicate] = changed
        attempts[replicate] = attempt_count

    randomization_match_error = float(
        max(
            np.max(np.abs(area_deviation - expected_area_deviation)),
            np.max(np.abs(changed_share - expected_changed_share)),
        )
    )
    attempts_exact_match = bool(np.array_equal(attempts, expected_attempts))
    if null_closure_error > VALIDATION_TOLERANCE:
        raise ValueError(
            f"Patch {patch_id}: null closure error {null_closure_error:.3g}"
        )
    if randomization_match_error > 1e-12 or not attempts_exact_match:
        raise ValueError(f"Patch {patch_id}: E9A randomization mismatch")

    temporary_path = output_path.with_name(f"{output_path.stem}_tmp.npz")
    np.savez_compressed(
        temporary_path,
        analysis_version=np.array([ANALYSIS_VERSION]),
        Patch_ID=np.array([patch_id], dtype=np.int32),
        replicates=np.array([replicates], dtype=np.int32),
        random_seed=np.array([RANDOM_SEED], dtype=np.int64),
        pairs=np.asarray(PAIRS, dtype=np.int8),
        settings=settings_array(),
        observed_duplicate=observed_duplicate,
        observed_emergent=observed_emergent,
        null_duplicate=null_duplicate,
        null_emergent=null_emergent,
        parameter_duplicate=parameter_duplicate,
        parameter_emergent=parameter_emergent,
        area_deviation=area_deviation,
        changed_share=changed_share,
        attempts=attempts,
        coalition_validation_error=np.array([coalition_validation_error]),
        observed_closure_error=np.array([observed_closure_error]),
        null_closure_error=np.array([null_closure_error]),
        parameter_closure_error=np.array([parameter_closure_error]),
        baseline_parameter_error=np.array([baseline_parameter_error]),
        randomization_match_error=np.array([randomization_match_error]),
        attempts_exact_match=np.array([attempts_exact_match]),
        max_negative_residual=np.array([max_negative_residual]),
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


def bootstrap_median_interval(
    group_values: np.ndarray, seed_offset: int
) -> tuple[float, float]:
    rng = np.random.default_rng(RANDOM_SEED + seed_offset)
    estimates = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for replicate in range(BOOTSTRAP_REPLICATES):
        sample = rng.choice(group_values, size=len(group_values), replace=True)
        estimates[replicate] = np.median(sample)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def median_or_nan(values: np.ndarray) -> float:
    return float(np.median(values)) if len(values) else np.nan


def load_arrays(
    patch_ids: list[int], replicates: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    observed_duplicate = np.empty((len(patch_ids), len(PAIRS)), dtype=float)
    observed_emergent = np.empty_like(observed_duplicate)
    null_duplicate = np.empty((len(patch_ids), replicates, len(PAIRS)), dtype=float)
    null_emergent = np.empty_like(null_duplicate)
    parameter_duplicate = np.empty(
        (len(patch_ids), len(all_settings()), len(PAIRS)), dtype=float
    )
    parameter_emergent = np.empty_like(parameter_duplicate)
    qa_records: list[dict[str, float | int | bool]] = []
    for patch_index, patch_id in enumerate(patch_ids):
        with np.load(cache_path(patch_id)) as data:
            observed_duplicate[patch_index] = data["observed_duplicate"]
            observed_emergent[patch_index] = data["observed_emergent"]
            null_duplicate[patch_index] = data["null_duplicate"]
            null_emergent[patch_index] = data["null_emergent"]
            parameter_duplicate[patch_index] = data["parameter_duplicate"]
            parameter_emergent[patch_index] = data["parameter_emergent"]
            qa_records.append(
                {
                    "Patch_ID": patch_id,
                    "replicates": replicates,
                    "coalition_validation_error": data[
                        "coalition_validation_error"
                    ][0],
                    "observed_closure_error": data["observed_closure_error"][0],
                    "null_closure_error": data["null_closure_error"][0],
                    "parameter_closure_error": data[
                        "parameter_closure_error"
                    ][0],
                    "baseline_parameter_error": data[
                        "baseline_parameter_error"
                    ][0],
                    "randomization_match_error": data[
                        "randomization_match_error"
                    ][0],
                    "attempts_exact_match": bool(data["attempts_exact_match"][0]),
                    "max_class_area_deviation": data["area_deviation"].max(),
                    "mean_changed_noncore_share": data["changed_share"].mean(),
                    "max_attempts": data["attempts"].max(),
                    "max_negative_residual": data["max_negative_residual"][0],
                    "all_values_finite": bool(
                        np.isfinite(data["observed_duplicate"]).all()
                        and np.isfinite(data["observed_emergent"]).all()
                        and np.isfinite(data["null_duplicate"]).all()
                        and np.isfinite(data["null_emergent"]).all()
                        and np.isfinite(data["parameter_duplicate"]).all()
                        and np.isfinite(data["parameter_emergent"]).all()
                    ),
                }
            )
    return (
        observed_duplicate,
        observed_emergent,
        null_duplicate,
        null_emergent,
        parameter_duplicate,
        parameter_emergent,
        pd.DataFrame(qa_records),
    )


def patch_summary(
    patch_ids: list[int],
    observed_duplicate: np.ndarray,
    observed_emergent: np.ndarray,
    null_duplicate: np.ndarray,
    null_emergent: np.ndarray,
) -> pd.DataFrame:
    records: list[dict[str, float | int | str | bool]] = []
    for patch_index, patch_id in enumerate(patch_ids):
        for pair_index, pair_name in enumerate(PAIR_NAMES):
            duplicate = observed_duplicate[patch_index, pair_index]
            emergent = observed_emergent[patch_index, pair_index]
            duplicate_null = null_duplicate[patch_index, :, pair_index]
            emergent_null = null_emergent[patch_index, :, pair_index]
            duplicate_excess = duplicate - duplicate_null.mean()
            emergence_deficit = emergent_null.mean() - emergent
            total = duplicate + emergent
            records.append(
                {
                    "Patch_ID": patch_id,
                    "pair": pair_name,
                    "primary_pair": pair_name in PRIMARY_PAIRS,
                    "observed_duplicate": duplicate,
                    "duplicate_null_mean": duplicate_null.mean(),
                    "duplicate_null_q025": np.quantile(duplicate_null, 0.025),
                    "duplicate_null_q975": np.quantile(duplicate_null, 0.975),
                    "duplicate_excess": duplicate_excess,
                    "duplicate_p_upper": (
                        1 + np.sum(duplicate_null >= duplicate - 1e-15)
                    )
                    / (1 + len(duplicate_null)),
                    "observed_emergent": emergent,
                    "emergent_null_mean": emergent_null.mean(),
                    "emergent_null_q025": np.quantile(emergent_null, 0.025),
                    "emergent_null_q975": np.quantile(emergent_null, 0.975),
                    "emergence_deficit": emergence_deficit,
                    "emergent_p_lower": (
                        1 + np.sum(emergent_null <= emergent + 1e-15)
                    )
                    / (1 + len(emergent_null)),
                    "observed_interaction": emergent - duplicate,
                    "null_interaction_mean": emergent_null.mean()
                    - duplicate_null.mean(),
                    "net_substitution_excess": duplicate_excess
                    + emergence_deficit,
                    "observed_duplicate_share": (
                        duplicate / total if total > 1e-15 else np.nan
                    ),
                }
            )
    return pd.DataFrame(records)


def parameter_summary(
    duplicate: np.ndarray,
    emergent: np.ndarray,
    overlap_group: np.ndarray,
) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    for setting_index, setting in enumerate(all_settings()):
        for pair_index, pair_name in enumerate(PAIR_NAMES):
            duplicate_values = duplicate[:, setting_index, pair_index]
            emergent_values = emergent[:, setting_index, pair_index]
            duplicate_group = grouped_values(duplicate_values, overlap_group)
            emergent_group = grouped_values(emergent_values, overlap_group)
            balance_group = grouped_values(
                duplicate_values - emergent_values, overlap_group
            )
            share = duplicate_values / np.where(
                duplicate_values + emergent_values > 1e-15,
                duplicate_values + emergent_values,
                np.nan,
            )
            share_group = np.asarray(
                [
                    np.nanmean(share[overlap_group == group])
                    for group in np.unique(overlap_group)
                    if not np.isnan(share[overlap_group == group]).all()
                ],
                dtype=float,
            )
            records.append(
                {
                    "setting": setting_id(*setting),
                    "adjacency": setting[0],
                    "min_patch_area_m2": setting[1],
                    "min_contact_pixels": setting[2],
                    "pair": pair_name,
                    "primary_pair": pair_name in PRIMARY_PAIRS,
                    "group_median_duplicate": np.median(duplicate_group),
                    "group_median_emergent": np.median(emergent_group),
                    "group_median_duplicate_minus_emergent": np.median(
                        balance_group
                    ),
                    "group_median_duplicate_share": median_or_nan(share_group),
                    "raw_urtz_median_duplicate": np.median(duplicate_values),
                    "raw_urtz_median_emergent": np.median(emergent_values),
                }
            )
    return pd.DataFrame(records)


def global_summary(
    observed_duplicate: np.ndarray,
    observed_emergent: np.ndarray,
    null_duplicate: np.ndarray,
    null_emergent: np.ndarray,
    parameter_frame: pd.DataFrame,
    overlap_group: np.ndarray,
) -> pd.DataFrame:
    unique_groups = np.unique(overlap_group)
    records: list[dict[str, float | int | str | bool]] = []
    for pair_index, pair_name in enumerate(PAIR_NAMES):
        duplicate = observed_duplicate[:, pair_index]
        emergent = observed_emergent[:, pair_index]
        duplicate_null = null_duplicate[:, :, pair_index]
        emergent_null = null_emergent[:, :, pair_index]
        duplicate_effect = duplicate - duplicate_null.mean(axis=1)
        emergence_deficit = emergent_null.mean(axis=1) - emergent
        net_substitution = duplicate_effect + emergence_deficit

        duplicate_group = grouped_values(duplicate, overlap_group)
        emergent_group = grouped_values(emergent, overlap_group)
        duplicate_null_group = np.vstack(
            [
                duplicate_null[overlap_group == group].mean(axis=0)
                for group in unique_groups
            ]
        )
        emergent_null_group = np.vstack(
            [
                emergent_null[overlap_group == group].mean(axis=0)
                for group in unique_groups
            ]
        )
        duplicate_stat = np.median(duplicate_group)
        emergent_stat = np.median(emergent_group)
        duplicate_null_stat = np.median(duplicate_null_group, axis=0)
        emergent_null_stat = np.median(emergent_null_group, axis=0)
        duplicate_p = (
            1 + np.sum(duplicate_null_stat >= duplicate_stat - 1e-15)
        ) / (1 + null_duplicate.shape[1])
        emergent_p = (
            1 + np.sum(emergent_null_stat <= emergent_stat + 1e-15)
        ) / (1 + null_emergent.shape[1])

        duplicate_effect_group = grouped_values(duplicate_effect, overlap_group)
        emergence_deficit_group = grouped_values(emergence_deficit, overlap_group)
        net_substitution_group = grouped_values(net_substitution, overlap_group)
        duplicate_ci = bootstrap_median_interval(
            duplicate_effect_group, 1000 + 100 * pair_index
        )
        emergent_ci = bootstrap_median_interval(
            emergence_deficit_group, 2000 + 100 * pair_index
        )
        net_ci = bootstrap_median_interval(
            net_substitution_group, 3000 + 100 * pair_index
        )
        total = duplicate + emergent
        share = duplicate / np.where(total > 1e-15, total, np.nan)
        share_group = np.asarray(
            [
                np.nanmean(share[overlap_group == group])
                for group in unique_groups
                if not np.isnan(share[overlap_group == group]).all()
            ]
        )
        selected_parameter = parameter_frame.loc[
            parameter_frame["pair"] == pair_name
        ]
        dominance_count = int(
            np.sum(
                selected_parameter[
                    "group_median_duplicate_minus_emergent"
                ].to_numpy()
                > 0
            )
        )
        records.append(
            {
                "pair": pair_name,
                "primary_pair": pair_name in PRIMARY_PAIRS,
                "n_urtz": len(duplicate),
                "n_overlap_groups": len(unique_groups),
                "observed_group_median_duplicate": duplicate_stat,
                "duplicate_null_group_median_mean": duplicate_null_stat.mean(),
                "duplicate_null_group_median_q025": np.quantile(
                    duplicate_null_stat, 0.025
                ),
                "duplicate_null_group_median_q975": np.quantile(
                    duplicate_null_stat, 0.975
                ),
                "duplicate_global_p_upper": duplicate_p,
                "median_group_duplicate_excess": np.median(
                    duplicate_effect_group
                ),
                "duplicate_excess_ci_low": duplicate_ci[0],
                "duplicate_excess_ci_high": duplicate_ci[1],
                "observed_group_median_emergent": emergent_stat,
                "emergent_null_group_median_mean": emergent_null_stat.mean(),
                "emergent_null_group_median_q025": np.quantile(
                    emergent_null_stat, 0.025
                ),
                "emergent_null_group_median_q975": np.quantile(
                    emergent_null_stat, 0.975
                ),
                "emergent_global_p_lower": emergent_p,
                "median_group_emergence_deficit": np.median(
                    emergence_deficit_group
                ),
                "emergence_deficit_ci_low": emergent_ci[0],
                "emergence_deficit_ci_high": emergent_ci[1],
                "median_group_net_substitution_excess": np.median(
                    net_substitution_group
                ),
                "net_substitution_excess_ci_low": net_ci[0],
                "net_substitution_excess_ci_high": net_ci[1],
                "observed_group_median_duplicate_share": median_or_nan(share_group),
                "parameter_duplicate_dominance_count": dominance_count,
                "parameter_duplicate_dominance_share": dominance_count
                / len(all_settings()),
            }
        )

    frame = pd.DataFrame(records)
    all_p = np.column_stack(
        [frame["duplicate_global_p_upper"], frame["emergent_global_p_lower"]]
    ).ravel()
    all_q = benjamini_hochberg(all_p).reshape(len(frame), 2)
    frame["duplicate_exploratory_q_all12"] = all_q[:, 0]
    frame["emergent_exploratory_q_all12"] = all_q[:, 1]
    frame["duplicate_primary_q_fdr"] = np.nan
    frame["emergent_primary_q_fdr"] = np.nan
    primary_index = np.flatnonzero(frame["primary_pair"].to_numpy())
    primary_p = np.column_stack(
        [
            frame.loc[primary_index, "duplicate_global_p_upper"],
            frame.loc[primary_index, "emergent_global_p_lower"],
        ]
    ).ravel()
    primary_q = benjamini_hochberg(primary_p).reshape(len(primary_index), 2)
    frame.loc[primary_index, "duplicate_primary_q_fdr"] = primary_q[:, 0]
    frame.loc[primary_index, "emergent_primary_q_fdr"] = primary_q[:, 1]

    e9 = pd.read_csv(RESULT_DIR / "e9_interaction_global.csv")
    e9 = e9.loc[e9["metric"] == "CorePC"].set_index("pair")
    frame["e9_robust_negative_interaction"] = [
        bool(e9.loc[pair_name, "robust_interaction"])
        and e9.loc[pair_name, "interaction_direction"] == "substitution"
        for pair_name in frame["pair"]
    ]
    frame["duplicate_fdr_gate"] = (
        frame["duplicate_primary_q_fdr"] < 0.05
    )
    frame["duplicate_ci_gate"] = frame["duplicate_excess_ci_low"] > 0
    frame["parameter_dominance_gate"] = (
        frame["parameter_duplicate_dominance_count"] >= 18
    )
    frame["excess_redundancy_supported"] = (
        frame["primary_pair"]
        & frame["duplicate_fdr_gate"]
        & frame["duplicate_ci_gate"]
        & frame["parameter_dominance_gate"]
        & frame["e9_robust_negative_interaction"]
    )
    frame["emergence_deficit_supported"] = (
        frame["primary_pair"]
        & (frame["emergent_primary_q_fdr"] < 0.05)
        & (frame["emergence_deficit_ci_low"] > 0)
        & frame["e9_robust_negative_interaction"]
    )
    return frame


def write_summary(global_frame: pd.DataFrame, qa: pd.DataFrame) -> None:
    lines = [
        "# E10 Topological Redundancy Summary",
        "",
        "## Design",
        "",
        f"- {len(qa)} URTZs and {int(qa['replicates'].iloc[0])} matched permutations per URTZ_source_boundaries_427.",
        "- CorePC Shapley interactions were exactly decomposed into duplicate and joint-emergent core reconnection mass.",
        "- L2+L4 and L2+L5 were the pre-specified follow-up pairs; four component tests shared one primary FDR family.",
        "- Global inference used 114 overlap groups and 2,000 cluster bootstrap replicates.",
        "",
        "## Results",
        "",
        "| Pair | Duplicate | Emergent | Duplicate excess (95% CI) | Emergence deficit (95% CI) | Duplicate q | Emergent q | Redundancy gate |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in global_frame.itertuples(index=False):
        duplicate_q = (
            f"{row.duplicate_primary_q_fdr:.3f}"
            if bool(row.primary_pair)
            else "exploratory"
        )
        emergent_q = (
            f"{row.emergent_primary_q_fdr:.3f}"
            if bool(row.primary_pair)
            else "exploratory"
        )
        lines.append(
            f"| {row.pair} | {row.observed_group_median_duplicate:.6f} | "
            f"{row.observed_group_median_emergent:.6f} | "
            f"{row.median_group_duplicate_excess:.6f} "
            f"[{row.duplicate_excess_ci_low:.6f}, {row.duplicate_excess_ci_high:.6f}] | "
            f"{row.median_group_emergence_deficit:.6f} "
            f"[{row.emergence_deficit_ci_low:.6f}, {row.emergence_deficit_ci_high:.6f}] | "
            f"{duplicate_q} | {emergent_q} | "
            f"{bool(row.excess_redundancy_supported)} |"
        )
    supported = global_frame.loc[global_frame["excess_redundancy_supported"]]
    deficit = global_frame.loc[global_frame["emergence_deficit_supported"]]
    lines.extend(
        [
            "",
            "## Locked gates",
            "",
            (
                "- Excess duplicate reconnection supported for: "
                + ", ".join(supported["pair"])
                if len(supported)
                else "- No primary pair passed the excess-redundancy gate."
            ),
            (
                "- Joint-emergence deficit supported for: "
                + ", ".join(deficit["pair"])
                if len(deficit)
                else "- No primary pair passed the joint-emergence-deficit gate."
            ),
            "",
            "## QA",
            "",
            f"- Maximum coalition validation error: {qa['coalition_validation_error'].max():.3g}.",
            f"- Maximum observed interaction closure error: {qa['observed_closure_error'].max():.3g}.",
            f"- Maximum null interaction closure error: {qa['null_closure_error'].max():.3g}.",
            f"- Maximum parameter interaction closure error: {qa['parameter_closure_error'].max():.3g}.",
            f"- Maximum E9A randomization match error: {qa['randomization_match_error'].max():.3g}.",
            "",
        ]
    )
    (RESULT_DIR / "e10_mechanism_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def aggregate_results(patch_ids: list[int], replicates: int) -> None:
    (
        observed_duplicate,
        observed_emergent,
        null_duplicate,
        null_emergent,
        parameter_duplicate,
        parameter_emergent,
        qa,
    ) = load_arrays(patch_ids, replicates)
    overlap = pd.read_csv(RESULT_DIR / "overlap_groups.csv").set_index("Patch_ID")
    overlap_group = overlap.loc[patch_ids, "overlap_group"].to_numpy()
    patch_frame = patch_summary(
        patch_ids,
        observed_duplicate,
        observed_emergent,
        null_duplicate,
        null_emergent,
    )
    patch_frame["overlap_group"] = patch_frame["Patch_ID"].map(
        overlap["overlap_group"]
    )
    parameter_frame = parameter_summary(
        parameter_duplicate, parameter_emergent, overlap_group
    )
    global_frame = global_summary(
        observed_duplicate,
        observed_emergent,
        null_duplicate,
        null_emergent,
        parameter_frame,
        overlap_group,
    )
    gate_frame = global_frame.loc[
        global_frame["primary_pair"],
        [
            "pair",
            "duplicate_primary_q_fdr",
            "duplicate_excess_ci_low",
            "duplicate_excess_ci_high",
            "parameter_duplicate_dominance_count",
            "e9_robust_negative_interaction",
            "duplicate_fdr_gate",
            "duplicate_ci_gate",
            "parameter_dominance_gate",
            "excess_redundancy_supported",
            "emergent_primary_q_fdr",
            "emergence_deficit_ci_low",
            "emergence_deficit_ci_high",
            "emergence_deficit_supported",
        ],
    ].copy()
    suffix = "" if len(patch_ids) == 405 and replicates == DEFAULT_REPLICATES else "_partial"
    patch_frame.to_csv(
        RESULT_DIR / f"e10_mechanism_patch{suffix}.csv", index=False
    )
    parameter_frame.to_csv(
        RESULT_DIR / f"e10_mechanism_parameter{suffix}.csv", index=False
    )
    global_frame.to_csv(
        RESULT_DIR / f"e10_mechanism_global{suffix}.csv", index=False
    )
    gate_frame.to_csv(
        RESULT_DIR / f"e10_mechanism_gate{suffix}.csv", index=False
    )
    qa.to_csv(RESULT_DIR / f"e10_mechanism_qa{suffix}.csv", index=False)
    if not suffix:
        write_summary(global_frame, qa)


def main() -> None:
    args = parse_args()
    if args.replicates > DEFAULT_REPLICATES:
        raise ValueError(
            f"E10 can reuse at most {DEFAULT_REPLICATES} E9A permutations"
        )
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
        f"Completed E10 for {len(patch_ids)} URTZs with "
        f"{args.replicates} matched permutations each"
    )


if __name__ == "__main__":
    main()
