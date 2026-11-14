from __future__ import annotations

from collections import Counter
from pathlib import Path
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "spatial"
RESULT_DIR = ROOT / "data" / "results" / "core"
OVERLAP_GROUP_THRESHOLD = 0.01


class UnionFind:
    def __init__(self, values: list[int]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: int) -> int:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            parent = self.parent[value]
            self.parent[value] = root
            value = parent
        return root

    def union(self, first: int, second: int) -> None:
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first != root_second:
            self.parent[root_second] = root_first


def load_selected_geometries() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    master = pd.read_csv(ROOT / "data" / "inputs" / "Study_units_405_attributes.csv")
    selected_ids = set(master["Patch_ID"].astype(int))

    urtz = gpd.read_file(DATA_DIR / "URTZ_source_boundaries_427.shp")
    urban = gpd.read_file(DATA_DIR / "Urban_source_boundaries_427.shp")
    urtz["Patch_ID"] = urtz["Patch_ID"].astype(int)
    urban["Patch_ID"] = urban["Patch_ID"].astype(int)
    urtz = urtz.loc[urtz["Patch_ID"].isin(selected_ids)].copy()
    urban = urban.loc[urban["Patch_ID"].isin(selected_ids)].copy()

    expected = set(master["Patch_ID"].astype(int))
    if set(urtz["Patch_ID"]) != expected:
        raise ValueError("Selected URTZ Patch_ID values do not match Study_units_405_attributes.csv")
    if set(urban["Patch_ID"]) != expected:
        raise ValueError("Selected urban Patch_ID values do not match Study_units_405_attributes.csv")
    return urtz.sort_values("Patch_ID"), urban.sort_values("Patch_ID"), master


def calculate_overlap(
    urtz: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    projected = urtz[["Patch_ID", "geometry"]].to_crs(6933).reset_index(drop=True)
    areas = projected.geometry.area.to_numpy()
    patch_ids = projected["Patch_ID"].to_numpy(dtype=int)
    candidates = projected.sindex.query(projected.geometry, predicate="intersects")

    records: list[dict[str, float | int | bool]] = []
    union_find = UnionFind(patch_ids.tolist())
    for first_index, second_index in zip(candidates[0], candidates[1]):
        if first_index >= second_index:
            continue
        overlap_area = projected.geometry.iloc[first_index].intersection(
            projected.geometry.iloc[second_index]
        ).area
        if overlap_area <= 1.0:
            continue
        fraction_smaller = overlap_area / min(areas[first_index], areas[second_index])
        fraction_larger = overlap_area / max(areas[first_index], areas[second_index])
        used_for_group = fraction_smaller > OVERLAP_GROUP_THRESHOLD
        first_id = int(patch_ids[first_index])
        second_id = int(patch_ids[second_index])
        if used_for_group:
            union_find.union(first_id, second_id)
        records.append(
            {
                "Patch_ID_1": first_id,
                "Patch_ID_2": second_id,
                "overlap_area_m2": overlap_area,
                "overlap_fraction_smaller": fraction_smaller,
                "overlap_fraction_larger": fraction_larger,
                "used_for_overlap_group": used_for_group,
            }
        )

    pairs = pd.DataFrame(records).sort_values(
        ["overlap_fraction_smaller", "Patch_ID_1", "Patch_ID_2"],
        ascending=[False, True, True],
    )

    components: dict[int, list[int]] = {}
    for patch_id in patch_ids:
        components.setdefault(union_find.find(int(patch_id)), []).append(int(patch_id))
    ordered_components = sorted(components.values(), key=lambda values: min(values))
    group_records = []
    for group_number, component in enumerate(ordered_components, start=1):
        group_id = f"OG{group_number:03d}"
        for patch_id in sorted(component):
            group_records.append(
                {
                    "Patch_ID": patch_id,
                    "overlap_group": group_id,
                    "overlap_group_size": len(component),
                    "is_overlap_group": len(component) > 1,
                }
            )
    groups = pd.DataFrame(group_records).sort_values("Patch_ID")

    sum_area = float(areas.sum())
    union_area = float(projected.geometry.union_all().area)
    grouped_pairs = pairs.loc[pairs["used_for_overlap_group"]]
    involved = set(grouped_pairs["Patch_ID_1"]) | set(grouped_pairs["Patch_ID_2"])
    summary = {
        "selected_urtz_count": len(projected),
        "positive_overlap_pair_count": len(pairs),
        "grouped_overlap_pair_count": len(grouped_pairs),
        "urtz_in_grouped_overlap_pairs": len(involved),
        "overlap_group_count": groups["overlap_group"].nunique(),
        "non_singleton_overlap_group_count": int(
            groups.loc[groups["is_overlap_group"], "overlap_group"].nunique()
        ),
        "largest_overlap_group_size": int(groups["overlap_group_size"].max()),
        "sum_urtz_area_km2": sum_area / 1_000_000,
        "union_urtz_area_km2": union_area / 1_000_000,
        "area_duplication_factor": sum_area / union_area,
    }
    return pairs, groups, summary


def audit_raster() -> tuple[dict[str, float | int | str], Counter[int]]:
    counts: Counter[int] = Counter()
    with rasterio.open(DATA_DIR / "Land_cover_operational_levels_L1_L6.tif") as source:
        for _, window in source.block_windows(1):
            array = source.read(1, window=window)
            values, value_counts = np.unique(array, return_counts=True)
            counts.update(dict(zip(values.tolist(), value_counts.tolist())))
        metadata: dict[str, float | int | str] = {
            "land_cover_width": source.width,
            "land_cover_height": source.height,
            "land_cover_crs": str(source.crs),
            "land_cover_resolution_x_degrees": source.res[0],
            "land_cover_resolution_y_degrees": source.res[1],
            "land_cover_nodata": str(source.nodata),
        }
    return metadata, counts


def main() -> None:
    warnings.filterwarnings("ignore", message="Could not detect GDAL data files")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    urtz, urban, master = load_selected_geometries()
    pairs, groups, overlap_summary = calculate_overlap(urtz)
    raster_metadata, raster_counts = audit_raster()

    audit: dict[str, float | int | str] = {
        "master_row_count": len(master),
        "selected_urtz_invalid_geometry_count": int((~urtz.is_valid).sum()),
        "selected_urban_invalid_geometry_count": int((~urban.is_valid).sum()),
        "selected_urtz_empty_geometry_count": int(urtz.is_empty.sum()),
        "selected_urban_empty_geometry_count": int(urban.is_empty.sum()),
        **overlap_summary,
        **raster_metadata,
    }
    for level, count in sorted(raster_counts.items()):
        audit[f"land_cover_pixel_count_value_{level}"] = count

    pairs.to_csv(RESULT_DIR / "overlap_pairs.csv", index=False)
    groups.to_csv(RESULT_DIR / "overlap_groups.csv", index=False)
    pd.DataFrame(
        [{"metric": key, "value": value} for key, value in audit.items()]
    ).to_csv(RESULT_DIR / "input_audit.csv", index=False)

    print(f"Selected URTZs: {len(urtz)}")
    print(f"Grouped overlap pairs: {overlap_summary['grouped_overlap_pair_count']}")
    print(f"Overlap groups: {overlap_summary['overlap_group_count']}")
    print(f"Area duplication factor: {overlap_summary['area_duplication_factor']:.3f}")
    print("Wrote v4 input-audit and overlap tables")


if __name__ == "__main__":
    main()
