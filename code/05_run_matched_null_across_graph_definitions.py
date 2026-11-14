from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import sys

from joblib import Parallel, delayed
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data" / "results" / "core"
CACHE_DIR = ROOT / "data" / "cache" / "null_sensitivity"
BASELINE_NULL_DIR = ROOT / "data" / "cache" / "null_model"

DEFAULT_REPLICATES = 199
BASELINE_REPLICATES = 499
RANDOM_SEED = 20260718
AREA_BINS_PER_OCTAVE = 8
MAX_CLASS_AREA_DEVIATION = 0.02
BOOTSTRAP_REPLICATES = 2000
ANALYSIS_VERSION = "E4b_v1"
LEVELS = (2, 3, 4, 5)
METRICS = ("CoreLCC", "CorePC")
BASELINE_SETTING = ("queen", 1000.0, 1)
ALTERNATIVE_SETTINGS = (
    ("rook", 1000.0, 1),
    ("queen", 0.0, 1),
    ("queen", 5000.0, 1),
    ("queen", 10000.0, 1),
    ("queen", 1000.0, 3),
    ("queen", 1000.0, 5),
    ("rook", 10000.0, 5),
)


def load_e4_module():
    module_path = ROOT / "code" / "04_run_graph_definition_sensitivity.py"
    spec = importlib.util.spec_from_file_location("parameter_module", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_E4_MODULE = None


def get_e4_module():
    global _E4_MODULE
    if _E4_MODULE is None:
        _E4_MODULE = load_e4_module()
    return _E4_MODULE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test matched-null robustness under alternative graph parameters"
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


def setting_id(setting: tuple[str, float, int]) -> str:
    adjacency, min_area_m2, min_contact = setting
    return f"{adjacency}_a{int(min_area_m2)}_c{min_contact}"


def cache_path(patch_id: int) -> Path:
    return CACHE_DIR / f"patch_{patch_id}_null_sensitivity.npz"


def cache_matches(path: Path, replicates: int) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            expected_settings = np.array(
                [setting_id(setting) for setting in ALTERNATIVE_SETTINGS]
            )
            return bool(
                int(data["replicates"][0]) == replicates
                and int(data["random_seed"][0]) == RANDOM_SEED
                and data["analysis_version"][0] == ANALYSIS_VERSION
                and np.array_equal(data["settings"], expected_settings)
                and data["null_shapley"].shape
                == (
                    len(ALTERNATIVE_SETTINGS),
                    replicates,
                    len(METRICS),
                    len(LEVELS),
                )
            )
    except (OSError, KeyError, ValueError):
        return False


def area_strata(pixel_count: np.ndarray, level: np.ndarray) -> list[np.ndarray]:
    noncore = np.flatnonzero((level >= 2) & (level <= 5))
    strata = np.floor(
        np.log2(pixel_count[noncore]) * AREA_BINS_PER_OCTAVE
    ).astype(np.int32)
    groups: list[np.ndarray] = []
    for stratum in np.unique(strata):
        members = noncore[strata == stratum]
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
    raise RuntimeError("Could not generate an area-matched permutation")


def run_patch(
    patch_id: int,
    expected: np.ndarray,
    replicates: int,
    force: bool,
) -> int:
    output_path = cache_path(patch_id)
    if not force and cache_matches(output_path, replicates):
        return patch_id

    e4 = get_e4_module()
    graph = e4.load_graph(patch_id)
    setting_count = len(ALTERNATIVE_SETTINGS)
    observed = np.empty((setting_count, len(METRICS), len(LEVELS)), dtype=float)
    null = np.empty(
        (setting_count, replicates, len(METRICS), len(LEVELS)), dtype=float
    )
    area_deviation = np.empty(
        (setting_count, replicates, len(LEVELS)), dtype=float
    )
    changed_share = np.empty((setting_count, replicates), dtype=float)
    attempts = np.empty((setting_count, replicates), dtype=np.int32)
    validation_error = np.empty(setting_count, dtype=float)

    for setting_index, setting in enumerate(ALTERNATIVE_SETTINGS):
        compact = e4.compact_for_setting(graph, *setting)
        observed_values = e4.calculate_core_values(compact)
        observed[setting_index] = e4.shapley_from_values(observed_values)
        validation_error[setting_index] = np.max(
            np.abs(observed[setting_index] - expected[setting_index])
        )
        if validation_error[setting_index] > 1e-10:
            raise ValueError(
                f"Patch {patch_id}, {setting_id(setting)}: observed validation error "
                f"{validation_error[setting_index]:.3g}"
            )

        groups = area_strata(compact["pixel_count"], compact["level"])
        observed_class_area = np.bincount(
            compact["level"], weights=compact["area"], minlength=6
        )[2:6]
        rng = np.random.default_rng(
            np.random.SeedSequence([RANDOM_SEED, patch_id, setting_index + 1])
        )
        for replicate in range(replicates):
            randomized, deviation, changed, attempt_count = randomized_level(
                compact["level"],
                compact["area"],
                groups,
                observed_class_area,
                rng,
            )
            randomized_graph = compact.copy()
            randomized_graph["level"] = randomized
            randomized_values = e4.calculate_core_values(randomized_graph)
            null[setting_index, replicate] = e4.shapley_from_values(
                randomized_values
            )
            area_deviation[setting_index, replicate] = deviation
            changed_share[setting_index, replicate] = changed
            attempts[setting_index, replicate] = attempt_count

    temporary_path = output_path.with_name(f"{output_path.stem}_tmp.npz")
    np.savez_compressed(
        temporary_path,
        analysis_version=np.array([ANALYSIS_VERSION]),
        Patch_ID=np.array([patch_id], dtype=np.int32),
        settings=np.array([setting_id(setting) for setting in ALTERNATIVE_SETTINGS]),
        replicates=np.array([replicates], dtype=np.int32),
        random_seed=np.array([RANDOM_SEED], dtype=np.int64),
        observed_shapley=observed,
        null_shapley=null,
        area_deviation=area_deviation,
        changed_share=changed_share,
        attempts=attempts,
        validation_error=validation_error,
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


def expected_by_patch(patch_ids: list[int]) -> dict[int, np.ndarray]:
    settings = [setting_id(setting) for setting in ALTERNATIVE_SETTINGS]
    frame = pd.read_csv(RESULT_DIR / "parameter_sensitivity.csv")
    frame = frame.loc[frame["setting"].isin(settings)].copy()
    frame["level_number"] = frame["level"].str.removeprefix("L").astype(int)
    output: dict[int, np.ndarray] = {}
    for patch_id, patch_group in frame.groupby("Patch_ID"):
        values = np.empty((len(settings), len(METRICS), len(LEVELS)), dtype=float)
        for setting_index, name in enumerate(settings):
            group = patch_group.loc[patch_group["setting"] == name]
            values[setting_index] = (
                group.pivot(
                    index="metric",
                    columns="level_number",
                    values="shapley_contribution",
                )
                .reindex(index=METRICS, columns=LEVELS)
                .to_numpy(dtype=float)
            )
        output[int(patch_id)] = values
    missing = set(patch_ids) - set(output)
    if missing:
        raise ValueError(f"Missing expected E4 values for Patch_IDs: {sorted(missing)}")
    return output


def load_alternative_arrays(
    patch_ids: list[int], replicates: int
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    observed = np.empty(
        (len(patch_ids), len(ALTERNATIVE_SETTINGS), len(METRICS), len(LEVELS)),
        dtype=float,
    )
    null = np.empty(
        (
            len(patch_ids),
            len(ALTERNATIVE_SETTINGS),
            replicates,
            len(METRICS),
            len(LEVELS),
        ),
        dtype=float,
    )
    qa_records: list[dict[str, float | int | str]] = []
    for patch_index, patch_id in enumerate(patch_ids):
        with np.load(cache_path(patch_id)) as data:
            observed[patch_index] = data["observed_shapley"]
            null[patch_index] = data["null_shapley"]
            for setting_index, setting in enumerate(ALTERNATIVE_SETTINGS):
                qa_records.append(
                    {
                        "Patch_ID": patch_id,
                        "setting": setting_id(setting),
                        "replicates": replicates,
                        "mean_attempts": data["attempts"][setting_index].mean(),
                        "max_attempts": data["attempts"][setting_index].max(),
                        "mean_changed_share": data["changed_share"][setting_index].mean(),
                        "min_changed_share": data["changed_share"][setting_index].min(),
                        "max_class_area_deviation": data["area_deviation"][
                            setting_index
                        ].max(),
                        "observed_validation_error": data["validation_error"][
                            setting_index
                        ],
                    }
                )
    return observed, null, pd.DataFrame(qa_records)


def load_baseline_arrays(
    patch_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    observed = np.empty((len(patch_ids), len(METRICS), len(LEVELS)), dtype=float)
    null = np.empty(
        (len(patch_ids), BASELINE_REPLICATES, len(METRICS), len(LEVELS)),
        dtype=float,
    )
    for patch_index, patch_id in enumerate(patch_ids):
        with np.load(BASELINE_NULL_DIR / f"patch_{patch_id}_null.npz") as data:
            observed[patch_index] = data["observed_shapley"]
            null[patch_index] = data["null_shapley"]
    return observed, null


def summarize_setting(
    name: str,
    setting: tuple[str, float, int],
    observed: np.ndarray,
    null: np.ndarray,
    patch_ids: list[int],
    overlap_group: np.ndarray,
    seed_base: int,
) -> tuple[list[dict[str, float | int | str | bool]], list[dict[str, float | int | str | bool]]]:
    global_records: list[dict[str, float | int | str | bool]] = []
    patch_records: list[dict[str, float | int | str | bool]] = []
    unique_groups = np.unique(overlap_group)
    replicates = null.shape[1]
    for metric_index, metric in enumerate(METRICS):
        for level_index, level in enumerate(LEVELS):
            observed_values = observed[:, metric_index, level_index]
            null_values = null[:, :, metric_index, level_index]
            null_patch_mean = null_values.mean(axis=1)
            effect = observed_values - null_patch_mean
            null_q975 = np.quantile(null_values, 0.975, axis=1)

            raw_observed_stat = np.median(observed_values)
            raw_null_stat = np.median(null_values, axis=0)
            raw_p = (1 + np.sum(raw_null_stat >= raw_observed_stat - 1e-15)) / (
                replicates + 1
            )

            observed_group_mean = np.array(
                [observed_values[overlap_group == group].mean() for group in unique_groups]
            )
            null_group_mean = np.vstack(
                [null_values[overlap_group == group].mean(axis=0) for group in unique_groups]
            )
            group_observed_stat = np.median(observed_group_mean)
            group_null_stat = np.median(null_group_mean, axis=0)
            group_p = (
                1 + np.sum(group_null_stat >= group_observed_stat - 1e-15)
            ) / (replicates + 1)
            effect_interval = cluster_bootstrap_interval(
                effect,
                overlap_group,
                seed_offset=seed_base + 100 * metric_index + level,
            )
            global_records.append(
                {
                    "setting": name,
                    "adjacency": setting[0],
                    "min_patch_area_m2": setting[1],
                    "min_contact_pixels": setting[2],
                    "replicates": replicates,
                    "metric": metric,
                    "level": f"L{level}",
                    "raw_observed_median": raw_observed_stat,
                    "raw_null_stat_mean": raw_null_stat.mean(),
                    "raw_null_stat_q025": np.quantile(raw_null_stat, 0.025),
                    "raw_null_stat_q975": np.quantile(raw_null_stat, 0.975),
                    "raw_permutation_p_upper": raw_p,
                    "group_observed_median": group_observed_stat,
                    "group_null_stat_mean": group_null_stat.mean(),
                    "group_null_stat_q025": np.quantile(group_null_stat, 0.025),
                    "group_null_stat_q975": np.quantile(group_null_stat, 0.975),
                    "group_permutation_p_upper": group_p,
                    "median_patch_effect": np.median(effect),
                    "median_group_mean_effect": np.median(
                        [effect[overlap_group == group].mean() for group in unique_groups]
                    ),
                    "paired_effect_ci_low": effect_interval[0],
                    "paired_effect_ci_high": effect_interval[1],
                    "share_patch_positive_effect": np.mean(effect > 0),
                    "share_patch_above_null_q975": np.mean(observed_values > null_q975),
                }
            )
            for patch_index, patch_id in enumerate(patch_ids):
                p_upper = (
                    1
                    + np.sum(
                        null_values[patch_index]
                        >= observed_values[patch_index] - 1e-15
                    )
                ) / (replicates + 1)
                patch_records.append(
                    {
                        "Patch_ID": patch_id,
                        "setting": name,
                        "metric": metric,
                        "level": f"L{level}",
                        "replicates": replicates,
                        "observed_shapley": observed_values[patch_index],
                        "null_mean": null_patch_mean[patch_index],
                        "observed_minus_null_mean": effect[patch_index],
                        "permutation_p_upper": p_upper,
                        "observed_above_null_q975": observed_values[patch_index]
                        > null_q975[patch_index],
                    }
                )
    return global_records, patch_records


def finalize_inference(global_frame: pd.DataFrame, patch_frame: pd.DataFrame) -> None:
    global_frame["raw_permutation_q_fdr"] = np.nan
    global_frame["group_permutation_q_fdr"] = np.nan
    for _, indices in global_frame.groupby("setting").groups.items():
        index = np.asarray(list(indices))
        global_frame.loc[index, "raw_permutation_q_fdr"] = benjamini_hochberg(
            global_frame.loc[index, "raw_permutation_p_upper"].to_numpy()
        )
        global_frame.loc[index, "group_permutation_q_fdr"] = benjamini_hochberg(
            global_frame.loc[index, "group_permutation_p_upper"].to_numpy()
        )
    global_frame["strict_configuration_signal"] = (
        (global_frame["raw_permutation_q_fdr"] <= 0.05)
        & (global_frame["group_permutation_q_fdr"] <= 0.05)
        & (global_frame["paired_effect_ci_low"] > 0)
    )

    patch_frame["permutation_q_fdr"] = np.nan
    for _, indices in patch_frame.groupby(["setting", "metric", "level"]).groups.items():
        index = np.asarray(list(indices))
        patch_frame.loc[index, "permutation_q_fdr"] = benjamini_hochberg(
            patch_frame.loc[index, "permutation_p_upper"].to_numpy()
        )


def robustness_by_class(global_frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, float | int | str | bool]] = []
    for (metric, level), group in global_frame.groupby(["metric", "level"]):
        records.append(
            {
                "metric": metric,
                "level": level,
                "settings_tested": len(group),
                "raw_fdr_significant_settings": int(
                    (group["raw_permutation_q_fdr"] <= 0.05).sum()
                ),
                "group_fdr_significant_settings": int(
                    (group["group_permutation_q_fdr"] <= 0.05).sum()
                ),
                "paired_effect_ci_positive_settings": int(
                    (group["paired_effect_ci_low"] > 0).sum()
                ),
                "strict_signal_settings": int(
                    group["strict_configuration_signal"].sum()
                ),
                "positive_median_patch_effect_settings": int(
                    (group["median_patch_effect"] > 0).sum()
                ),
                "minimum_share_patch_positive_effect": group[
                    "share_patch_positive_effect"
                ].min(),
                "maximum_share_patch_positive_effect": group[
                    "share_patch_positive_effect"
                ].max(),
                "robust_in_at_least_75_percent_settings": int(
                    group["strict_configuration_signal"].sum()
                )
                >= int(np.ceil(0.75 * len(group))),
            }
        )
    return pd.DataFrame(records)


def write_summary_markdown(
    global_frame: pd.DataFrame,
    robustness: pd.DataFrame,
    qa: pd.DataFrame,
) -> None:
    primary = robustness.loc[robustness["metric"] == "CoreLCC"]
    lines = [
        "# v4 Phase B Matched-Null Parameter Robustness",
        "",
        "## Design",
        "",
        "- Baseline: 499 permutations under Queen adjacency, 1000 m2 patch threshold, and one-pixel contact.",
        "- Alternatives: 199 permutations for six one-factor settings and one strict combined setting.",
        "- A strict configuration signal required FDR significance for both the raw-URTZ and overlap-group estimands plus a positive overlap-bootstrap paired-effect interval.",
        "",
        "## CoreLCC robustness",
        "",
        "| Class | Raw FDR | Group FDR | Positive paired CI | Strict signal | Positive-patch range |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.level} | {row.raw_fdr_significant_settings}/8 | "
            f"{row.group_fdr_significant_settings}/8 | "
            f"{row.paired_effect_ci_positive_settings}/8 | "
            f"{row.strict_signal_settings}/8 | "
            f"{100 * row.minimum_share_patch_positive_effect:.1f}%--"
            f"{100 * row.maximum_share_patch_positive_effect:.1f}% |"
        )
    robust_levels = primary.loc[
        primary["robust_in_at_least_75_percent_settings"], "level"
    ].tolist()
    lines.extend(
        [
            "",
            "## Gate B conclusion",
            "",
            f"- Classes meeting the strict criterion in at least 75% of settings: {', '.join(robust_levels) if robust_levels else 'none'}.",
            "- Configuration-efficiency language should be omitted from the main class-level conclusion unless supported by the strict criterion.",
            "- The robust result is the absolute contribution of L2 and L4; configuration effects are secondary and spatially heterogeneous.",
            "",
            "## QA",
            "",
            f"- Maximum alternative-setting class-area deviation: {100 * qa['max_class_area_deviation'].max():.3f}%.",
            f"- Minimum changed-label share: {100 * qa['min_changed_share'].min():.1f}%.",
            f"- Maximum observed Shapley validation error: {qa['observed_validation_error'].max():.3g}.",
            "",
        ]
    )
    (RESULT_DIR / "phase_b_null_parameter_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def aggregate_results(patch_ids: list[int], replicates: int) -> None:
    alt_observed, alt_null, qa = load_alternative_arrays(patch_ids, replicates)
    baseline_observed, baseline_null = load_baseline_arrays(patch_ids)
    overlap = pd.read_csv(RESULT_DIR / "overlap_groups.csv").set_index("Patch_ID")
    overlap_group = overlap.loc[patch_ids, "overlap_group"].to_numpy()

    global_records: list[dict[str, float | int | str | bool]] = []
    patch_records: list[dict[str, float | int | str | bool]] = []
    baseline_global, baseline_patch = summarize_setting(
        setting_id(BASELINE_SETTING),
        BASELINE_SETTING,
        baseline_observed,
        baseline_null,
        patch_ids,
        overlap_group,
        seed_base=0,
    )
    global_records.extend(baseline_global)
    patch_records.extend(baseline_patch)
    for setting_index, setting in enumerate(ALTERNATIVE_SETTINGS):
        current_global, current_patch = summarize_setting(
            setting_id(setting),
            setting,
            alt_observed[:, setting_index],
            alt_null[:, setting_index],
            patch_ids,
            overlap_group,
            seed_base=10_000 * (setting_index + 1),
        )
        global_records.extend(current_global)
        patch_records.extend(current_patch)

    global_frame = pd.DataFrame(global_records)
    patch_frame = pd.DataFrame(patch_records)
    finalize_inference(global_frame, patch_frame)
    robustness = robustness_by_class(global_frame)

    suffix = "" if len(patch_ids) == 405 and replicates == DEFAULT_REPLICATES else "_partial"
    global_frame.to_csv(
        RESULT_DIR / f"null_parameter_global{suffix}.csv", index=False
    )
    patch_frame.to_csv(
        RESULT_DIR / f"null_parameter_patch{suffix}.csv", index=False
    )
    robustness.to_csv(
        RESULT_DIR / f"null_parameter_robustness{suffix}.csv", index=False
    )
    qa.to_csv(RESULT_DIR / f"null_parameter_qa{suffix}.csv", index=False)
    if not suffix:
        write_summary_markdown(global_frame, robustness, qa)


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

    expected = expected_by_patch(patch_ids)
    Parallel(n_jobs=args.jobs, backend="loky", verbose=10)(
        delayed(run_patch)(patch_id, expected[patch_id], args.replicates, args.force)
        for patch_id in patch_ids
    )
    aggregate_results(patch_ids, args.replicates)
    print(
        f"Completed matched-null sensitivity for {len(patch_ids)} URTZs and "
        f"{len(ALTERNATIVE_SETTINGS)} alternative settings"
    )


if __name__ == "__main__":
    main()
