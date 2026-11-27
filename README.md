# LandscapeGraph

Data, analysis scripts, and figure source tables for:

**Separating redundancy from synergy in urban–rural connectivity graphs: exact decomposition, resistance transitions, and urban green-infrastructure planning**

Lin Zhang, Zhaoming Tong, Tao Lin, Zhaowu Yu, Zihao Wu, Yaolin Liu, and Weibo Ma (2026)

## Repository layout

- `data/spatial/`
  - `URTZ_mapping_boundaries_405.gpkg`: 405 delineated urban–rural transition zone (URTZ) polygons across Yunnan Province, China.
  - `Urban_mapping_boundaries_valid_405.gpkg`: 405 validated urban core polygons derived from GHS-BUILT-S R2023A (>= 5 km^2).
- `data/inputs/`
  - `Selected_URTZ_405_and_overlap_groups.csv`: URTZ identifiers and 114 spatial overlap-cluster assignments (EPSG:6933).
  - `Study_units_405_attributes.csv`: multi-sensor validation attributes (MOD11A2 LST, MOD16A2 ET, mean terrain slope, radial width, directional anisotropy CVdir, and MODIS QC metrics).
- `results/`: equal-area (EPSG:6933) connectivity tables, null-model outputs, scale and grain checks, resistance-sensitivity grids, and patch-level deletion tables supporting Figures 2–6, Supplementary Figures S1–S2, and Supplementary Tables S1–S17.
- `code/`: Python scripts for equal-area graph construction, exact Shapley and D/E decomposition, continuous cost-weighted CorePCw analysis, native 10 m grain checks, null inference, and figure generation.
- `figures/`: 300 DPI PNG copies of Figures 1–6 and Supplementary Figures S1–S2.

## Mapping of result tables to manuscript outputs

| File in `results/` | Manuscript / Supplement target |
|---|---|
| `urtz_rs_validation_summary.csv` | Table S1, Figure 2 |
| `equal_area_vs_wgs84_concordance.csv` | Table S3 |
| `eq6933_24defs_stability.csv`, `eq6933_24defs_per_urtz.csv` | Table S4, Figure 3b |
| `eq6933_windows_6_9_12km_summary.csv`, `eq6933_windows_6_9_12km_per_urtz.csv` | Table S5, Figure 2f, Figure S1b |
| `Table1_fixed_equal_area.csv`, `equal_area_urtz_summary.csv` | Tables S6–S7, Figures 2–5 |
| `eq6933_null_contributions.csv` | Table S8, Figure 3a |
| `grain_10m_vs_30m_summary.csv`, `grain_10m_vs_30m_paired_40urtz.csv` | Table S9, Figure 3c–d |
| `eq6933_null_interactions.csv`, `eq6933_null_DE_decomposition.csv` | Table S10, Figure 4b |
| `eq6933_order_free_typology.csv` | Table S11, Figure 4c–d |
| `node_leverage_class_summary.csv`, `node_removal_global.csv` | Tables S12–S13 |
| `TableS_conditional_patch_portfolios.csv`, `e11_summary.csv`, `e12_summary.csv`, `e12_paired_results.csv`, `e12_paired_mechanism_accounting.csv` | Tables S14–S16, Figure S2 |
| `resistance_sensitivity_summary.csv`, `Table_S_Resistance_Summary_Formatted.csv`, `resistance_sensitivity_per_urtz.csv` | Table S17, Figure 6a–d |

## Environment and scripts

Install Python dependencies in a virtual or conda environment (Python >= 3.10):

```bash
pip install -r requirements.txt
```

Scripts in `code/` run in numbered order:

1. `01_equal_area_connectivity.py`: EPSG:6933 (30 m) fixed-core patch graphs, 16 exact coalitions, Shapley values, and D/E decomposition.
2. `02_differential_resistance_sensitivity.py`: 30 continuous resistance-dispersal scenarios (CorePCw, multi-source Dijkstra).
3. `03_case_study_corridors.py`: routed corridor extraction for URTZs #113, #257, and #43.
4. `04_10m_vs_30m_grain_sensitivity.py`: native 10 m vs. 30 m ESA WorldCover comparison (n = 40).
5. `05_urtz_boundary_validation.py`: MOD11A2 LST, MOD16A2 ET, topographic anisotropy, and buffer checks.
6. `06_null_model_24defs_and_buffers.py`: 499 area-matched null relabelings, 24 graph definitions, order-free typology, and 6–12 km fixed buffers.
7. `07_conditional_patch_portfolios.py`: Tarjan articulation leverage and conditional vs. static patch removal.
8. `plot_fig01_framework.py`, `plot_figs02_to_06.py`, `plot_supp_figs.py`: figure rendering.

Raw 10 m GeoTIFF tiles and multi-year MODIS rasters are not mirrored here due to size and are publicly available from their original archives:

- ESA WorldCover 2021 v200: https://doi.org/10.5281/zenodo.7254221 (Zanaga et al. 2022)
- GHS-BUILT-S R2023A: https://doi.org/10.2905/9F06F36F-4B11-47EC-ABB0-4F8B7B1D72EA (Pesaresi and Politis 2023)
- MOD13Q1 v061: https://doi.org/10.5067/MODIS/MOD13Q1.061 (Didan 2021)
- MOD11A2 v061: https://doi.org/10.5067/MODIS/MOD11A2.061 (Wan et al. 2021)
- MOD16A2 v061: https://doi.org/10.5067/MODIS/MOD16A2.061 (Running et al. 2021)

## Citation

If you use the boundaries, tables, or code in this repository, please cite:

Zhang, L., Z. Tong, T. Lin, Z. Yu, Z. Wu, Y. Liu, and W. Ma. 2026. "LandscapeGraph: Derived URTZ boundaries, equal-area connectivity decomposition code, and figure source datasets." GitHub. https://github.com/ZhangLin7/LandscapeGraph

## Licensing

- Code is released under the MIT License (`LICENSE`).
- Derived boundaries, result tables, and figures are released under CC BY 4.0 (`DATA_LICENSE.md`).
