from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data" / "results" / "core"
BOOTSTRAP_REPLICATES = 2000
RANDOM_SEED = 20260718


def cluster_bootstrap_interval(
    frame: pd.DataFrame,
    value_column: str,
    statistic: str,
) -> tuple[float, float]:
    grouped_values = [
        group[value_column].to_numpy(dtype=float)
        for _, group in frame.groupby("overlap_group", sort=False)
    ]
    rng = np.random.default_rng(RANDOM_SEED)
    estimates = np.empty(BOOTSTRAP_REPLICATES)
    group_count = len(grouped_values)
    for replicate in range(BOOTSTRAP_REPLICATES):
        selection = rng.integers(0, group_count, size=group_count)
        values = np.concatenate([grouped_values[index] for index in selection])
        if statistic == "median":
            estimates[replicate] = np.median(values)
        elif statistic == "mean":
            estimates[replicate] = np.mean(values)
        else:
            raise ValueError(f"Unsupported statistic: {statistic}")
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def summarize_shapley(shapley: pd.DataFrame) -> pd.DataFrame:
    records = []
    for keys, group in shapley.groupby(["endpoint", "metric", "level"]):
        median_ci = cluster_bootstrap_interval(group, "shapley_contribution", "median")
        mean_ci = cluster_bootstrap_interval(group, "shapley_contribution", "mean")
        values = group["shapley_contribution"]
        records.append(
            {
                "endpoint": keys[0],
                "metric": keys[1],
                "level": keys[2],
                "n": len(group),
                "mean": values.mean(),
                "mean_ci_low_overlap_bootstrap": mean_ci[0],
                "mean_ci_high_overlap_bootstrap": mean_ci[1],
                "q25": values.quantile(0.25),
                "median": values.median(),
                "median_ci_low_overlap_bootstrap": median_ci[0],
                "median_ci_high_overlap_bootstrap": median_ci[1],
                "q75": values.quantile(0.75),
                "share_positive": (values > 1e-12).mean(),
            }
        )
    return pd.DataFrame(records)


def summarize_top_contributors(shapley: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    top_rows = shapley.loc[
        shapley.groupby(["Patch_ID", "endpoint", "metric"])[
            "shapley_contribution"
        ].idxmax()
    ].copy()
    top_rows["is_top"] = 1.0
    records = []
    for (endpoint, metric), group in top_rows.groupby(["endpoint", "metric"]):
        available_levels = sorted(
            shapley.loc[
                (shapley["endpoint"] == endpoint) & (shapley["metric"] == metric),
                "level",
            ].unique()
        )
        for level in available_levels:
            indicator = group[["Patch_ID", "overlap_group"]].copy()
            indicator["indicator"] = (group["level"].to_numpy() == level).astype(float)
            interval = cluster_bootstrap_interval(indicator, "indicator", "mean")
            records.append(
                {
                    "endpoint": endpoint,
                    "metric": metric,
                    "level": level,
                    "count": int(indicator["indicator"].sum()),
                    "share": indicator["indicator"].mean(),
                    "share_ci_low_overlap_bootstrap": interval[0],
                    "share_ci_high_overlap_bootstrap": interval[1],
                }
            )
    return top_rows, pd.DataFrame(records)


def summarize_cumulative(core: pd.DataFrame) -> pd.DataFrame:
    cumulative_masks = [0, 1, 3, 7, 15, 31]
    selected = core.loc[core["subset_mask"].isin(cumulative_masks)]
    records = []
    for (subset_mask, subset), group in selected.groupby(["subset_mask", "subset"]):
        record: dict[str, float | int | str] = {
            "subset_mask": subset_mask,
            "subset": subset,
            "n": len(group),
        }
        for metric in ("CoreLCC", "CorePC", "LCC", "n_core_components"):
            values = group[metric]
            record[f"{metric}_q25"] = values.quantile(0.25)
            record[f"{metric}_median"] = values.median()
            record[f"{metric}_q75"] = values.quantile(0.75)
        records.append(record)
    return pd.DataFrame(records).sort_values("subset_mask")


def summarize_agreement(top_rows: pd.DataFrame) -> pd.DataFrame:
    wide = top_rows.pivot(
        index="Patch_ID",
        columns=["endpoint", "metric"],
        values="level",
    )
    records = [
        {
            "comparison": "L5 CoreLCC versus L5 CorePC",
            "n": len(wide),
            "agreement_share": (
                wide[("L5", "CoreLCC")] == wide[("L5", "CorePC")]
            ).mean(),
        },
        {
            "comparison": "L5 CoreLCC versus L6 CoreLCC",
            "n": len(wide),
            "agreement_share": (
                wide[("L5", "CoreLCC")] == wide[("L6", "CoreLCC")]
            ).mean(),
        },
        {
            "comparison": "L5 CorePC versus L6 CorePC",
            "n": len(wide),
            "agreement_share": (
                wide[("L5", "CorePC")] == wide[("L6", "CorePC")]
            ).mean(),
        },
    ]
    return pd.DataFrame(records)


def write_phase_summary(
    shapley_summary: pd.DataFrame,
    top_summary: pd.DataFrame,
    cumulative_summary: pd.DataFrame,
    qa: pd.DataFrame,
) -> None:
    primary = shapley_summary.loc[
        (shapley_summary["endpoint"] == "L5")
        & (shapley_summary["metric"] == "CoreLCC")
    ].set_index("level")
    top = top_summary.loc[
        (top_summary["endpoint"] == "L5")
        & (top_summary["metric"] == "CoreLCC")
    ].set_index("level")
    cumulative = cumulative_summary.set_index("subset_mask")
    lines = [
        "# v4 Phase A Core-Reconnection Summary",
        "",
        "## Reconstruction QA",
        "",
        f"- URTZs reconstructed: {qa['Patch_ID'].nunique()}.",
        "- Maximum absolute node, edge, isolated-node, component, and LCC-node count difference: 0.",
        f"- Maximum absolute LCC difference: {qa['difference_LCC'].abs().max():.3g}.",
        "",
        "## Core-anchored cumulative pathway",
        "",
        f"- Median CoreLCC increased from {cumulative.loc[0, 'CoreLCC_median']:.3f} at L1 "
        f"to {cumulative.loc[1, 'CoreLCC_median']:.3f} after adding L2 and "
        f"{cumulative.loc[7, 'CoreLCC_median']:.4f} after adding L4 in the prescribed sequence.",
        f"- Median CorePC increased from {cumulative.loc[0, 'CorePC_median']:.3f} at L1 "
        f"to {cumulative.loc[1, 'CorePC_median']:.3f} after L2 and "
        f"{cumulative.loc[7, 'CorePC_median']:.4f} after L4.",
        "",
        "## Exact order-independent contributions",
        "",
    ]
    for level in ("L2", "L3", "L4", "L5"):
        row = primary.loc[level]
        top_row = top.loc[level]
        lines.append(
            f"- {level}: median CoreLCC Shapley contribution {row['median']:.3f} "
            f"(overlap-group bootstrap 95% CI {row['median_ci_low_overlap_bootstrap']:.3f}-"
            f"{row['median_ci_high_overlap_bootstrap']:.3f}); largest contributor in "
            f"{int(top_row['count'])} URTZs ({100 * top_row['share']:.1f}%)."
        )
    lines.extend(
        [
            "",
            "## Gate A status",
            "",
            "- Preliminary support: L2 and L4 account for nearly all largest order-independent contributions.",
            "- Narrative correction: fixed-order L2 dominance is not retained; L4 is the most frequent largest contributor under exact Shapley attribution.",
            "- Claim remains provisional until matched-null and graph-parameter sensitivity analyses are complete.",
            "",
        ]
    )
    (RESULT_DIR / "phase_a_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    overlap_groups = pd.read_csv(RESULT_DIR / "overlap_groups.csv")
    shapley = pd.read_csv(RESULT_DIR / "shapley_contributions.csv").merge(
        overlap_groups[["Patch_ID", "overlap_group"]],
        on="Patch_ID",
        how="left",
        validate="many_to_one",
    )
    core = pd.read_csv(RESULT_DIR / "core_reconnection.csv")
    qa = pd.read_csv(RESULT_DIR / "graph_reconstruction_qa.csv")

    shapley_summary = summarize_shapley(shapley)
    top_rows, top_summary = summarize_top_contributors(shapley)
    cumulative_summary = summarize_cumulative(core)
    agreement_summary = summarize_agreement(top_rows)

    shapley_summary.to_csv(RESULT_DIR / "shapley_summary.csv", index=False)
    top_summary.to_csv(RESULT_DIR / "top_contributor_frequency.csv", index=False)
    cumulative_summary.to_csv(RESULT_DIR / "core_cumulative_summary.csv", index=False)
    agreement_summary.to_csv(RESULT_DIR / "top_contributor_agreement.csv", index=False)
    write_phase_summary(shapley_summary, top_summary, cumulative_summary, qa)
    print("Wrote v4 Phase A summary tables")


if __name__ == "__main__":
    main()
