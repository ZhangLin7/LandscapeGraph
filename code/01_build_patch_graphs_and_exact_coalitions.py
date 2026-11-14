from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import factorial
from pathlib import Path
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "spatial"
RESULT_DIR = ROOT / "data" / "results" / "core"
CACHE_DIR = ROOT / "data" / "cache"
GRAPH_CACHE_DIR = CACHE_DIR / "graphs"
PATCH_RESULT_DIR = CACHE_DIR / "core_results"
PATCH_SHAPLEY_DIR = CACHE_DIR / "shapley_results"
PATCH_QA_DIR = CACHE_DIR / "qa_results"
PRIMARY_MIN_PATCH_AREA_M2 = 1000.0
METRES_PER_DEGREE = 111_320.0
LEVELS = (1, 2, 3, 4, 5, 6)
ADDED_LEVELS = (2, 3, 4, 5, 6)


@dataclass
class PatchGraph:
    node_level: np.ndarray
    node_pixel_count: np.ndarray
    node_area_m2: np.ndarray
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_cardinal_contacts: np.ndarray
    edge_diagonal_contacts: np.ndarray
    pixel_area_m2: float


class DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int32)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, value: int) -> int:
        root = value
        while self.parent[root] != root:
            root = int(self.parent[root])
        while self.parent[value] != value:
            parent = int(self.parent[value])
            self.parent[value] = root
            value = parent
        return root

    def union(self, first: int, second: int) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root == second_root:
            return
        if self.rank[first_root] < self.rank[second_root]:
            first_root, second_root = second_root, first_root
        self.parent[second_root] = first_root
        if self.rank[first_root] == self.rank[second_root]:
            self.rank[first_root] += 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate core-anchored connectivity metrics")
    parser.add_argument("--patch-id", type=int, action="append", help="Process only selected Patch_ID values")
    parser.add_argument("--limit", type=int, help="Process the first N selected patches")
    parser.add_argument("--force", action="store_true", help="Rebuild graph and patch results")
    return parser.parse_args()


def pixel_area_m2(source: rasterio.io.DatasetReader) -> float:
    center_latitude = (source.bounds.top + source.bounds.bottom) / 2
    latitude_scale = METRES_PER_DEGREE
    longitude_scale = METRES_PER_DEGREE * np.cos(np.deg2rad(center_latitude))
    return float(abs(source.transform.a * source.transform.e) * latitude_scale * longitude_scale)


def contact_codes(
    node_map: np.ndarray,
    shifts: tuple[tuple[int, int], ...],
    base: int,
) -> tuple[np.ndarray, np.ndarray]:
    encoded_parts: list[np.ndarray] = []
    for row_shift, column_shift in shifts:
        if row_shift >= 0:
            first_rows = slice(0, node_map.shape[0] - row_shift)
            second_rows = slice(row_shift, node_map.shape[0])
        else:
            first_rows = slice(-row_shift, node_map.shape[0])
            second_rows = slice(0, node_map.shape[0] + row_shift)
        if column_shift >= 0:
            first_columns = slice(0, node_map.shape[1] - column_shift)
            second_columns = slice(column_shift, node_map.shape[1])
        else:
            first_columns = slice(-column_shift, node_map.shape[1])
            second_columns = slice(0, node_map.shape[1] + column_shift)

        first = node_map[first_rows, first_columns]
        second = node_map[second_rows, second_columns]
        valid = (first > 0) & (second > 0) & (first != second)
        if not np.any(valid):
            continue
        first_values = first[valid].astype(np.int64, copy=False)
        second_values = second[valid].astype(np.int64, copy=False)
        lower = np.minimum(first_values, second_values)
        upper = np.maximum(first_values, second_values)
        encoded_parts.append(lower * base + upper)

    if not encoded_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    encoded = np.concatenate(encoded_parts)
    return np.unique(encoded, return_counts=True)


def build_patch_graph(
    level_array: np.ndarray,
    area_per_pixel: float,
) -> PatchGraph:
    structure = np.ones((3, 3), dtype=np.uint8)
    node_map = np.zeros(level_array.shape, dtype=np.int32)
    node_levels: list[np.ndarray] = []
    node_pixel_counts: list[np.ndarray] = []
    next_node_id = 1

    for level in LEVELS:
        labels, component_count = ndimage.label(level_array == level, structure=structure)
        if component_count == 0:
            continue
        counts = np.bincount(labels.ravel())[1:].astype(np.int64)
        lookup = np.zeros(component_count + 1, dtype=np.int32)
        lookup[1:] = np.arange(
            next_node_id,
            next_node_id + component_count,
            dtype=np.int32,
        )
        level_pixels = labels > 0
        node_map[level_pixels] = lookup[labels[level_pixels]]
        node_levels.append(np.full(component_count, level, dtype=np.uint8))
        node_pixel_counts.append(counts)
        next_node_id += component_count

    node_level = np.concatenate(node_levels)
    node_pixel_count = np.concatenate(node_pixel_counts)
    node_area = node_pixel_count.astype(float) * area_per_pixel
    node_count = len(node_level)
    base = node_count + 1

    cardinal_codes, cardinal_counts = contact_codes(
        node_map,
        shifts=((0, 1), (1, 0)),
        base=base,
    )
    diagonal_codes, diagonal_counts = contact_codes(
        node_map,
        shifts=((1, 1), (1, -1)),
        base=base,
    )
    all_codes = np.union1d(cardinal_codes, diagonal_codes)
    cardinal_all = np.zeros(len(all_codes), dtype=np.int64)
    diagonal_all = np.zeros(len(all_codes), dtype=np.int64)
    if len(cardinal_codes):
        cardinal_all[np.searchsorted(all_codes, cardinal_codes)] = cardinal_counts
    if len(diagonal_codes):
        diagonal_all[np.searchsorted(all_codes, diagonal_codes)] = diagonal_counts

    edge_u = (all_codes // base - 1).astype(np.int32)
    edge_v = (all_codes % base - 1).astype(np.int32)
    return PatchGraph(
        node_level=node_level,
        node_pixel_count=node_pixel_count,
        node_area_m2=node_area,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_cardinal_contacts=cardinal_all,
        edge_diagonal_contacts=diagonal_all,
        pixel_area_m2=area_per_pixel,
    )


def save_graph(graph: PatchGraph, path: Path) -> None:
    np.savez_compressed(
        path,
        node_level=graph.node_level,
        node_pixel_count=graph.node_pixel_count,
        node_area_m2=graph.node_area_m2,
        edge_u=graph.edge_u,
        edge_v=graph.edge_v,
        edge_cardinal_contacts=graph.edge_cardinal_contacts,
        edge_diagonal_contacts=graph.edge_diagonal_contacts,
        pixel_area_m2=np.array([graph.pixel_area_m2]),
    )


def load_graph(path: Path) -> PatchGraph:
    with np.load(path) as data:
        return PatchGraph(
            node_level=data["node_level"],
            node_pixel_count=data["node_pixel_count"],
            node_area_m2=data["node_area_m2"],
            edge_u=data["edge_u"],
            edge_v=data["edge_v"],
            edge_cardinal_contacts=data["edge_cardinal_contacts"],
            edge_diagonal_contacts=data["edge_diagonal_contacts"],
            pixel_area_m2=float(data["pixel_area_m2"][0]),
        )


def subset_label(subset_mask: int) -> str:
    levels = ["L1"]
    levels.extend(
        f"L{level}"
        for bit, level in enumerate(ADDED_LEVELS)
        if subset_mask & (1 << bit)
    )
    return "+".join(levels)


def calculate_subset_metrics(
    graph: PatchGraph,
    subset_mask: int,
    min_patch_area_m2: float = PRIMARY_MIN_PATCH_AREA_M2,
    adjacency: str = "queen",
    min_contact_pixels: int = 1,
) -> dict[str, float | int | str]:
    included_levels = {1}
    included_levels.update(
        level
        for bit, level in enumerate(ADDED_LEVELS)
        if subset_mask & (1 << bit)
    )
    valid_node = graph.node_area_m2 >= min_patch_area_m2
    included_node = valid_node & np.isin(graph.node_level, list(included_levels))
    included_indices = np.flatnonzero(included_node)

    if adjacency == "rook":
        contacts = graph.edge_cardinal_contacts
    elif adjacency == "queen":
        contacts = graph.edge_cardinal_contacts + graph.edge_diagonal_contacts
    else:
        raise ValueError(f"Unknown adjacency rule: {adjacency}")
    included_edge = (
        (contacts >= min_contact_pixels)
        & included_node[graph.edge_u]
        & included_node[graph.edge_v]
    )
    edge_u = graph.edge_u[included_edge]
    edge_v = graph.edge_v[included_edge]

    disjoint_set = DisjointSet(len(graph.node_level))
    for first, second in zip(edge_u, edge_v):
        disjoint_set.union(int(first), int(second))

    roots = np.fromiter(
        (disjoint_set.find(int(index)) for index in included_indices),
        dtype=np.int32,
        count=len(included_indices),
    )
    unique_roots, component_inverse = np.unique(roots, return_inverse=True)
    component_area = np.bincount(
        component_inverse,
        weights=graph.node_area_m2[included_indices],
    )
    component_node_count = np.bincount(component_inverse)
    largest_component_index = int(np.argmax(component_area))
    total_area = float(component_area.sum())
    lcc_area = float(component_area[largest_component_index])

    degrees = np.bincount(
        np.concatenate([edge_u, edge_v]),
        minlength=len(graph.node_level),
    )
    isolated_count = int(np.sum(degrees[included_indices] == 0))

    core_indices = np.flatnonzero(included_node & (graph.node_level == 1))
    core_roots = np.fromiter(
        (disjoint_set.find(int(index)) for index in core_indices),
        dtype=np.int32,
        count=len(core_indices),
    )
    _, core_inverse = np.unique(core_roots, return_inverse=True)
    core_component_area = np.bincount(
        core_inverse,
        weights=graph.node_area_m2[core_indices],
    )
    total_core_area = float(core_component_area.sum())
    core_lcc = float(core_component_area.max() / total_core_area)
    core_pc = float(np.sum((core_component_area / total_core_area) ** 2))

    return {
        "subset_mask": subset_mask,
        "subset": subset_label(subset_mask),
        "n_nodes": len(included_indices),
        "n_edges": len(edge_u),
        "n_isolated_nodes": isolated_count,
        "n_components": len(unique_roots),
        "total_area_m2": total_area,
        "lcc_area_m2": lcc_area,
        "LCC": lcc_area / total_area,
        "lcc_n_nodes": int(component_node_count[largest_component_index]),
        "total_core_area_m2": total_core_area,
        "largest_core_component_area_m2": float(core_component_area.max()),
        "n_core_components": len(core_component_area),
        "CoreLCC": core_lcc,
        "CorePC": core_pc,
    }


def calculate_all_subsets(graph: PatchGraph, patch_id: int) -> pd.DataFrame:
    records = []
    for subset_mask in range(1 << len(ADDED_LEVELS)):
        record = calculate_subset_metrics(graph, subset_mask)
        record["Patch_ID"] = patch_id
        records.append(record)
    return pd.DataFrame(records)


def calculate_shapley(core_results: pd.DataFrame, patch_id: int) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    for endpoint, levels in (("L5", (2, 3, 4, 5)), ("L6", (2, 3, 4, 5, 6))):
        level_bits = {level: ADDED_LEVELS.index(level) for level in levels}
        full_mask = sum(1 << bit for bit in level_bits.values())
        values_by_metric = {
            metric: core_results.set_index("subset_mask")[metric].to_dict()
            for metric in ("CoreLCC", "CorePC")
        }
        member_count = len(levels)
        for metric, values in values_by_metric.items():
            total_change = values[full_mask] - values[0]
            for level in levels:
                bit = level_bits[level]
                contribution = 0.0
                other_levels = [candidate for candidate in levels if candidate != level]
                for subset_choice in range(1 << len(other_levels)):
                    subset_mask = 0
                    subset_size = 0
                    for other_index, other_level in enumerate(other_levels):
                        if subset_choice & (1 << other_index):
                            subset_mask |= 1 << level_bits[other_level]
                            subset_size += 1
                    weight = (
                        factorial(subset_size)
                        * factorial(member_count - subset_size - 1)
                        / factorial(member_count)
                    )
                    contribution += weight * (
                        values[subset_mask | (1 << bit)] - values[subset_mask]
                    )
                records.append(
                    {
                        "Patch_ID": patch_id,
                        "endpoint": endpoint,
                        "metric": metric,
                        "level": f"L{level}",
                        "shapley_contribution": contribution,
                        "total_core_change": total_change,
                        "share_of_total_change": (
                            contribution / total_change if total_change > 1e-12 else np.nan
                        ),
                    }
                )
    return pd.DataFrame(records)


def cumulative_mask(level: int) -> int:
    if level == 1:
        return 0
    return (1 << (level - 1)) - 1


def calculate_qa(
    core_results: pd.DataFrame,
    existing_metrics: pd.DataFrame,
    patch_id: int,
) -> pd.DataFrame:
    records = []
    current = core_results.set_index("subset_mask")
    existing_patch = existing_metrics.loc[existing_metrics["Patch_ID"] == patch_id].set_index(
        "level"
    )
    for level in LEVELS:
        reconstructed = current.loc[cumulative_mask(level)]
        existing = existing_patch.loc[level]
        record: dict[str, float | int] = {"Patch_ID": patch_id, "level": level}
        for metric in (
            "n_nodes",
            "n_edges",
            "n_isolated_nodes",
            "n_components",
            "total_area_m2",
            "lcc_area_m2",
            "LCC",
            "lcc_n_nodes",
        ):
            record[f"existing_{metric}"] = existing[metric]
            record[f"reconstructed_{metric}"] = reconstructed[metric]
            record[f"difference_{metric}"] = reconstructed[metric] - existing[metric]
        records.append(record)
    return pd.DataFrame(records)


def build_or_load_graph(
    source: rasterio.io.DatasetReader,
    geometry,
    patch_id: int,
    area_per_pixel: float,
    force: bool,
) -> PatchGraph:
    graph_path = GRAPH_CACHE_DIR / f"patch_{patch_id}.npz"
    if graph_path.exists() and not force:
        return load_graph(graph_path)
    clipped, _ = mask(
        source,
        [geometry],
        crop=True,
        all_touched=True,
        nodata=0,
        filled=True,
    )
    graph = build_patch_graph(clipped[0], area_per_pixel)
    save_graph(graph, graph_path)
    return graph


def aggregate_patch_outputs() -> int:
    core_paths = sorted(PATCH_RESULT_DIR.glob("patch_*_core.csv"))
    shapley_paths = sorted(PATCH_SHAPLEY_DIR.glob("patch_*_shapley.csv"))
    qa_paths = sorted(PATCH_QA_DIR.glob("patch_*_qa.csv"))
    if not core_paths:
        return 0
    core = pd.concat((pd.read_csv(path) for path in core_paths), ignore_index=True)
    shapley = pd.concat((pd.read_csv(path) for path in shapley_paths), ignore_index=True)
    qa = pd.concat((pd.read_csv(path) for path in qa_paths), ignore_index=True)
    core.to_csv(RESULT_DIR / "core_reconnection_partial.csv", index=False)
    shapley.to_csv(RESULT_DIR / "shapley_contributions_partial.csv", index=False)
    qa.to_csv(RESULT_DIR / "graph_reconstruction_qa_partial.csv", index=False)

    patch_count = core["Patch_ID"].nunique()
    if patch_count == 405:
        core.to_csv(RESULT_DIR / "core_reconnection.csv", index=False)
        shapley.to_csv(RESULT_DIR / "shapley_contributions.csv", index=False)
        qa.to_csv(RESULT_DIR / "graph_reconstruction_qa.csv", index=False)
    return int(patch_count)


def main() -> None:
    args = parse_args()
    warnings.filterwarnings("ignore", message="Could not detect GDAL data files")
    for directory in (
        RESULT_DIR,
        GRAPH_CACHE_DIR,
        PATCH_RESULT_DIR,
        PATCH_SHAPLEY_DIR,
        PATCH_QA_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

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

    urtz = gpd.read_file(DATA_DIR / "URTZ_source_boundaries_427.shp")[["Patch_ID", "geometry"]]
    urtz["Patch_ID"] = urtz["Patch_ID"].astype(int)
    urtz = urtz.set_index("Patch_ID")
    existing_metrics = pd.read_csv(RESULT_DIR / "reference_network_metrics.csv")

    with rasterio.open(DATA_DIR / "Land_cover_operational_levels_L1_L6.tif") as source:
        area_per_pixel = pixel_area_m2(source)
        print(f"Pixel area: {area_per_pixel:.6f} m2")
        for sequence, patch_id in enumerate(patch_ids, start=1):
            core_path = PATCH_RESULT_DIR / f"patch_{patch_id}_core.csv"
            shapley_path = PATCH_SHAPLEY_DIR / f"patch_{patch_id}_shapley.csv"
            qa_path = PATCH_QA_DIR / f"patch_{patch_id}_qa.csv"
            if (
                core_path.exists()
                and shapley_path.exists()
                and qa_path.exists()
                and not args.force
            ):
                print(f"[{sequence}/{len(patch_ids)}] Patch {patch_id}: cached")
                continue
            graph = build_or_load_graph(
                source,
                urtz.loc[patch_id, "geometry"],
                patch_id,
                area_per_pixel,
                args.force,
            )
            core_results = calculate_all_subsets(graph, patch_id)
            shapley = calculate_shapley(core_results, patch_id)
            qa = calculate_qa(core_results, existing_metrics, patch_id)
            core_results.to_csv(core_path, index=False)
            shapley.to_csv(shapley_path, index=False)
            qa.to_csv(qa_path, index=False)
            max_lcc_error = qa["difference_LCC"].abs().max()
            print(
                f"[{sequence}/{len(patch_ids)}] Patch {patch_id}: "
                f"nodes={len(graph.node_level)}, edges={len(graph.edge_u)}, "
                f"max LCC error={max_lcc_error:.3g}"
            )

    aggregate_count = aggregate_patch_outputs()
    print(f"Aggregated patch count: {aggregate_count}")


if __name__ == "__main__":
    main()
