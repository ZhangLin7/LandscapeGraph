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
CACHE_DIR = ROOT / "data" / "cache" / "node_leverage"

MIN_PATCH_AREA_M2 = 1000.0
MIN_CONTACT_PIXELS = 1
ANALYSIS_VERSION = "E5_v1"
RANDOM_SEED = 20260718
LOSS_TOLERANCE = 1e-15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate exact non-core node-removal leverage"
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


def cache_path(patch_id: int) -> Path:
    return CACHE_DIR / f"patch_{patch_id}_node_leverage.npz"


def cache_matches(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            return bool(
                data["analysis_version"][0] == ANALYSIS_VERSION
                and float(data["min_patch_area_m2"][0]) == MIN_PATCH_AREA_M2
                and int(data["min_contact_pixels"][0]) == MIN_CONTACT_PIXELS
            )
    except (OSError, KeyError, ValueError):
        return False


def load_compact_graph(patch_id: int) -> dict[str, np.ndarray | sparse.csr_matrix]:
    with np.load(GRAPH_DIR / f"patch_{patch_id}.npz") as data:
        original_level = data["node_level"]
        original_area = data["node_area_m2"]
        original_u = data["edge_u"]
        original_v = data["edge_v"]
        contacts = data["edge_cardinal_contacts"] + data["edge_diagonal_contacts"]

    retained = (original_area >= MIN_PATCH_AREA_M2) & (original_level <= 5)
    original_index = np.flatnonzero(retained)
    remap = np.full(len(original_level), -1, dtype=np.int32)
    remap[original_index] = np.arange(len(original_index), dtype=np.int32)
    retained_edge = retained[original_u] & retained[original_v] & (
        contacts >= MIN_CONTACT_PIXELS
    )
    edge_u = remap[original_u[retained_edge]]
    edge_v = remap[original_v[retained_edge]]
    node_count = len(original_index)
    adjacency = sparse.coo_matrix(
        (
            np.ones(2 * len(edge_u), dtype=np.uint8),
            (np.concatenate([edge_u, edge_v]), np.concatenate([edge_v, edge_u])),
        ),
        shape=(node_count, node_count),
    ).tocsr()
    adjacency.sort_indices()
    return {
        "original_index": original_index.astype(np.int32),
        "level": original_level[original_index].astype(np.uint8),
        "area": original_area[original_index].astype(np.float64),
        "adjacency": adjacency,
    }


def weighted_articulation_losses(
    adjacency: sparse.csr_matrix,
    core_weight: np.ndarray,
) -> dict[str, np.ndarray | float]:
    node_count = adjacency.shape[0]
    discovery = np.full(node_count, -1, dtype=np.int32)
    low = np.full(node_count, -1, dtype=np.int32)
    parent = np.full(node_count, -1, dtype=np.int32)
    component = np.full(node_count, -1, dtype=np.int32)
    subtree_core = core_weight.astype(np.float64, copy=True)
    separated_sum = np.zeros(node_count, dtype=np.float64)
    separated_square_sum = np.zeros(node_count, dtype=np.float64)
    separated_max = np.zeros(node_count, dtype=np.float64)
    separated_positive_count = np.zeros(node_count, dtype=np.int32)
    component_totals: list[float] = []
    time = 0

    for root in range(node_count):
        if discovery[root] >= 0:
            continue
        component_id = len(component_totals)
        discovery[root] = time
        low[root] = time
        component[root] = component_id
        time += 1
        stack_nodes = [root]
        stack_positions = [int(adjacency.indptr[root])]

        while stack_nodes:
            node = stack_nodes[-1]
            position = stack_positions[-1]
            end = int(adjacency.indptr[node + 1])
            if position < end:
                neighbour = int(adjacency.indices[position])
                stack_positions[-1] += 1
                if discovery[neighbour] < 0:
                    parent[neighbour] = node
                    discovery[neighbour] = time
                    low[neighbour] = time
                    component[neighbour] = component_id
                    time += 1
                    stack_nodes.append(neighbour)
                    stack_positions.append(int(adjacency.indptr[neighbour]))
                elif neighbour != parent[node]:
                    low[node] = min(low[node], discovery[neighbour])
                continue

            stack_nodes.pop()
            stack_positions.pop()
            parent_node = int(parent[node])
            if parent_node >= 0:
                subtree_core[parent_node] += subtree_core[node]
                low[parent_node] = min(low[parent_node], low[node])
                if low[node] >= discovery[parent_node]:
                    weight = subtree_core[node]
                    separated_sum[parent_node] += weight
                    separated_square_sum[parent_node] += weight * weight
                    separated_max[parent_node] = max(
                        separated_max[parent_node], weight
                    )
                    if weight > 0:
                        separated_positive_count[parent_node] += 1

        component_totals.append(float(subtree_core[root]))

    component_totals_array = np.asarray(component_totals, dtype=np.float64)
    component_core = component_totals_array[component]
    remainder = component_core - core_weight - separated_sum
    remainder[np.abs(remainder) < 1e-9] = 0.0
    if np.any(remainder < -1e-6):
        raise ValueError("Negative core remainder in articulation decomposition")
    remainder = np.maximum(remainder, 0.0)

    split_square_sum = separated_square_sum + np.square(remainder)
    split_max = np.maximum(separated_max, remainder)
    total_core = core_weight.sum()
    baseline_corepc = float(
        np.square(component_totals_array / total_core).sum()
    )
    corepc_loss = (
        np.square(component_core) - split_square_sum
    ) / np.square(total_core)
    corepc_loss = np.maximum(corepc_loss, 0.0)

    sorted_totals = np.sort(component_totals_array)
    largest_total = float(sorted_totals[-1])
    second_largest = float(sorted_totals[-2]) if len(sorted_totals) > 1 else 0.0
    largest_count = int(np.sum(component_totals_array == largest_total))
    other_largest_by_component = np.full(len(component_totals_array), largest_total)
    if largest_count == 1:
        largest_component = int(np.argmax(component_totals_array))
        other_largest_by_component[largest_component] = second_largest
    new_largest = np.maximum(other_largest_by_component[component], split_max)
    baseline_corelcc = largest_total / total_core
    corelcc_loss = baseline_corelcc - new_largest / total_core
    corelcc_loss = np.maximum(corelcc_loss, 0.0)

    split_positive_count = separated_positive_count + (remainder > 0).astype(np.int32)
    return {
        "component": component,
        "component_core": component_core,
        "split_positive_count": split_positive_count,
        "largest_split_core": split_max,
        "CorePC_loss": corepc_loss,
        "CoreLCC_loss": corelcc_loss,
        "baseline_CorePC": baseline_corepc,
        "baseline_CoreLCC": baseline_corelcc,
        "total_core_area_m2": total_core,
    }


def brute_core_metrics(
    adjacency: sparse.csr_matrix,
    level: np.ndarray,
    area: np.ndarray,
    removed_node: int | None = None,
) -> tuple[float, float]:
    retained = np.ones(len(level), dtype=bool)
    if removed_node is not None:
        retained[removed_node] = False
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
    return float(shares.max()), float(np.square(shares).sum())


def run_patch(
    patch_id: int,
    expected_corelcc: float,
    expected_corepc: float,
    force: bool,
) -> int:
    output_path = cache_path(patch_id)
    if not force and cache_matches(output_path):
        return patch_id

    graph = load_compact_graph(patch_id)
    level = graph["level"]
    area = graph["area"]
    adjacency = graph["adjacency"]
    core_weight = np.where(level == 1, area, 0.0)
    leverage = weighted_articulation_losses(adjacency, core_weight)
    baseline_error = max(
        abs(float(leverage["baseline_CoreLCC"]) - expected_corelcc),
        abs(float(leverage["baseline_CorePC"]) - expected_corepc),
    )
    if baseline_error > 1e-10:
        raise ValueError(
            f"Patch {patch_id}: baseline core-metric error {baseline_error:.3g}"
        )

    noncore = level != 1
    noncore_index = np.flatnonzero(noncore)
    corepc_loss = leverage["CorePC_loss"][noncore_index]
    corelcc_loss = leverage["CoreLCC_loss"][noncore_index]
    degree = np.diff(adjacency.indptr)[noncore_index].astype(np.int32)
    core_neighbour_count = np.fromiter(
        (
            np.sum(
                level[
                    adjacency.indices[
                        adjacency.indptr[node] : adjacency.indptr[node + 1]
                    ]
                ]
                == 1
            )
            for node in noncore_index
        ),
        dtype=np.int32,
        count=len(noncore_index),
    )

    positive = np.flatnonzero(corepc_loss > LOSS_TOLERANCE)
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, patch_id]))
    validation_candidates = positive[np.argsort(corepc_loss[positive])[-3:]].tolist()
    zero_candidates = np.flatnonzero(corepc_loss <= LOSS_TOLERANCE)
    if len(zero_candidates):
        validation_candidates.extend(
            rng.choice(
                zero_candidates,
                size=min(2, len(zero_candidates)),
                replace=False,
            ).tolist()
        )
    max_validation_error = 0.0
    for candidate_position in validation_candidates:
        compact_node = int(noncore_index[candidate_position])
        removed_corelcc, removed_corepc = brute_core_metrics(
            adjacency, level, area, compact_node
        )
        max_validation_error = max(
            max_validation_error,
            abs(
                float(leverage["baseline_CorePC"])
                - removed_corepc
                - corepc_loss[candidate_position]
            ),
            abs(
                float(leverage["baseline_CoreLCC"])
                - removed_corelcc
                - corelcc_loss[candidate_position]
            ),
        )
    if max_validation_error > 1e-10:
        raise ValueError(
            f"Patch {patch_id}: node-removal validation error "
            f"{max_validation_error:.3g}"
        )

    area_noncore = area[noncore_index]
    temporary_path = output_path.with_name(f"{output_path.stem}_tmp.npz")
    np.savez_compressed(
        temporary_path,
        analysis_version=np.array([ANALYSIS_VERSION]),
        Patch_ID=np.array([patch_id], dtype=np.int32),
        min_patch_area_m2=np.array([MIN_PATCH_AREA_M2]),
        min_contact_pixels=np.array([MIN_CONTACT_PIXELS], dtype=np.int32),
        compact_node_index=noncore_index.astype(np.int32),
        original_node_index=graph["original_index"][noncore_index],
        level=level[noncore_index],
        area_m2=area_noncore,
        degree=degree,
        core_neighbour_count=core_neighbour_count,
        component_core_area_m2=leverage["component_core"][noncore_index],
        split_core_part_count=leverage["split_positive_count"][noncore_index],
        largest_split_core_area_m2=leverage["largest_split_core"][noncore_index],
        CorePC_loss=corepc_loss,
        CoreLCC_loss=corelcc_loss,
        CorePC_loss_per_km2=corepc_loss / (area_noncore / 1e6),
        CoreLCC_loss_per_km2=corelcc_loss / (area_noncore / 1e6),
        baseline_CorePC=np.array([leverage["baseline_CorePC"]]),
        baseline_CoreLCC=np.array([leverage["baseline_CoreLCC"]]),
        total_core_area_m2=np.array([leverage["total_core_area_m2"]]),
        baseline_validation_error=np.array([baseline_error]),
        node_validation_error=np.array([max_validation_error]),
        validation_node_count=np.array([len(validation_candidates)], dtype=np.int32),
    )
    temporary_path.replace(output_path)
    return patch_id


def expected_core_metrics() -> dict[int, tuple[float, float]]:
    frame = pd.read_csv(RESULT_DIR / "core_reconnection.csv")
    full = frame.loc[frame["subset_mask"] == 15, ["Patch_ID", "CoreLCC", "CorePC"]]
    return {
        int(row.Patch_ID): (float(row.CoreLCC), float(row.CorePC))
        for row in full.itertuples(index=False)
    }


def aggregate_results(patch_ids: list[int]) -> None:
    patch_records: list[dict[str, float | int]] = []
    positive_frames: list[pd.DataFrame] = []
    qa_records: list[dict[str, float | int]] = []
    class_totals = {
        level: {
            "node_count": 0,
            "positive_count": 0,
            "area_m2": 0.0,
            "positive_area_m2": 0.0,
            "positive_losses": [],
        }
        for level in range(2, 6)
    }

    for patch_id in patch_ids:
        with np.load(cache_path(patch_id)) as data:
            level = data["level"]
            area = data["area_m2"]
            corepc_loss = data["CorePC_loss"]
            positive = corepc_loss > LOSS_TOLERANCE
            total_area = area.sum()
            positive_area = area[positive].sum()
            patch_records.append(
                {
                    "Patch_ID": patch_id,
                    "n_noncore_nodes": len(level),
                    "n_positive_leverage_nodes": int(positive.sum()),
                    "positive_node_share": positive.mean(),
                    "noncore_area_m2": total_area,
                    "positive_leverage_area_m2": positive_area,
                    "positive_area_share": positive_area / total_area,
                    "baseline_CorePC": data["baseline_CorePC"][0],
                    "baseline_CoreLCC": data["baseline_CoreLCC"][0],
                    "max_single_node_CorePC_loss": corepc_loss.max(initial=0.0),
                    "max_single_node_CoreLCC_loss": data["CoreLCC_loss"].max(
                        initial=0.0
                    ),
                    "max_CorePC_loss_per_km2": data["CorePC_loss_per_km2"].max(
                        initial=0.0
                    ),
                }
            )
            qa_records.append(
                {
                    "Patch_ID": patch_id,
                    "baseline_validation_error": data[
                        "baseline_validation_error"
                    ][0],
                    "node_validation_error": data["node_validation_error"][0],
                    "validation_node_count": data["validation_node_count"][0],
                }
            )
            if np.any(positive):
                positive_frames.append(
                    pd.DataFrame(
                        {
                            "Patch_ID": patch_id,
                            "compact_node_index": data["compact_node_index"][positive],
                            "original_node_index": data["original_node_index"][positive],
                            "level": [f"L{value}" for value in level[positive]],
                            "area_m2": area[positive],
                            "degree": data["degree"][positive],
                            "core_neighbour_count": data["core_neighbour_count"][
                                positive
                            ],
                            "split_core_part_count": data[
                                "split_core_part_count"
                            ][positive],
                            "CorePC_loss": corepc_loss[positive],
                            "CoreLCC_loss": data["CoreLCC_loss"][positive],
                            "CorePC_loss_per_km2": data[
                                "CorePC_loss_per_km2"
                            ][positive],
                        }
                    )
                )
            for class_level in range(2, 6):
                selected = level == class_level
                selected_positive = selected & positive
                totals = class_totals[class_level]
                totals["node_count"] += int(selected.sum())
                totals["positive_count"] += int(selected_positive.sum())
                totals["area_m2"] += float(area[selected].sum())
                totals["positive_area_m2"] += float(area[selected_positive].sum())
                if np.any(selected_positive):
                    totals["positive_losses"].append(corepc_loss[selected_positive])

    patch_frame = pd.DataFrame(patch_records)
    qa_frame = pd.DataFrame(qa_records)
    positive_frame = (
        pd.concat(positive_frames, ignore_index=True)
        if positive_frames
        else pd.DataFrame()
    )
    class_records = []
    for class_level, totals in class_totals.items():
        losses = (
            np.concatenate(totals["positive_losses"])
            if totals["positive_losses"]
            else np.array([], dtype=float)
        )
        class_records.append(
            {
                "level": f"L{class_level}",
                "node_count": totals["node_count"],
                "positive_leverage_count": totals["positive_count"],
                "positive_node_share": totals["positive_count"]
                / totals["node_count"],
                "area_m2": totals["area_m2"],
                "positive_leverage_area_m2": totals["positive_area_m2"],
                "positive_area_share": totals["positive_area_m2"]
                / totals["area_m2"],
                "positive_CorePC_loss_q25": np.quantile(losses, 0.25)
                if len(losses)
                else np.nan,
                "positive_CorePC_loss_median": np.median(losses)
                if len(losses)
                else np.nan,
                "positive_CorePC_loss_q75": np.quantile(losses, 0.75)
                if len(losses)
                else np.nan,
            }
        )
    class_frame = pd.DataFrame(class_records)

    suffix = "" if len(patch_ids) == 405 else "_partial"
    patch_frame.to_csv(
        RESULT_DIR / f"node_leverage_patch_summary{suffix}.csv", index=False
    )
    qa_frame.to_csv(RESULT_DIR / f"node_leverage_qa{suffix}.csv", index=False)
    class_frame.to_csv(
        RESULT_DIR / f"node_leverage_class_summary{suffix}.csv", index=False
    )
    if not positive_frame.empty:
        positive_frame.to_csv(
            RESULT_DIR / f"node_leverage_positive{suffix}.csv.gz",
            index=False,
            compression="gzip",
        )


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

    expected = expected_core_metrics()
    Parallel(n_jobs=args.jobs, backend="loky", verbose=10)(
        delayed(run_patch)(
            patch_id,
            expected[patch_id][0],
            expected[patch_id][1],
            args.force,
        )
        for patch_id in patch_ids
    )
    aggregate_results(patch_ids)
    print(f"Completed exact node-leverage analysis for {len(patch_ids)} URTZs")


if __name__ == "__main__":
    main()
