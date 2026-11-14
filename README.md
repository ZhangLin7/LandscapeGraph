# Final data and code package

This package supports the final manuscript:

**Avoiding double-counted connectivity benefits: a redundancy-aware management framework for farmland and restoration portfolios**

It contains only the data, results, code, figure source files, and final figures needed to reproduce the final analyses. Exploratory outputs, QA/validation logs, verification documents, caches, and candidate figure versions are excluded.

## Contents

- `code/` — final analysis pipeline for the fixed-core graphs, Shapley values, null relabellings, graph-definition sensitivity, patch leverage, interactions, D/E decomposition, and conditional portfolios.
- `data/inputs/` — selected URTZ units and overlap groups.
- `data/spatial/` — land-cover raster, URTZ and urban boundaries, and provincial boundaries used by the analysis.
- `data/results/` — selected final result tables for core graphs, interactions, D/E decomposition, leverage, and context portfolios.
- `fig/code/` — shared plotting utilities.
- `code/` — final table, figure, supplement, and manuscript-build scripts.
- `results/` — final source tables for Tables 1–3, the 24-definition and radius summaries, and the manuscript numbers.
- `figures/` — final Figures 1–5 and the editable framework PPTX.

## Environment

Use the supplied environment file:

```bash
conda env create -f environment.yml
conda activate cropland-connectivity
```

or install the Python requirements:

```bash
pip install -r requirements.txt
```

## Run order

From the package root:

```bash
python code/00_check_inputs_and_build_overlap_groups.py
python code/01_build_patch_graphs_and_exact_coalitions.py
python code/02_summarize_reconnection_and_shapley.py
python code/03_run_area_matched_label_null.py
python code/04_run_graph_definition_sensitivity.py
python code/05_run_matched_null_across_graph_definitions.py
python code/06_compute_single_patch_connectivity_loss.py
python code/07_compare_targeted_and_random_patch_removal.py
python code/08_compute_pairwise_shapley_interactions.py
python code/10_decompose_duplicate_and_emergent_reconnection.py
python code/11_compare_standalone_and_conditional_portfolios.py
python code/13_link_conditional_class_gains_to_reconnection_decomposition.py

python code/14_revision_core_tables.py
python code/18_radius_sensitivity.py
python code/19_tables.py
python code/15_fig3_area.py
python code/16_fig4_redundancy.py
python code/17_fig5_planning.py
python code/28_fig2_study.py
python code/21_supplementary_figs.py
python code/24_build_full_supplement.py
python code/37_framework_icons.py
python code/40_framework_v4_pptx.py
python code/50_build_docx_humanized.py
```

The final figure and manuscript files are already included. Running the build scripts regenerates them.

## Output mapping

- **Fig. 1** — `figures/Fig01_framework.*`; editable `figures/Fig_framework_final_checked.pptx`
- **Fig. 2** — `figures/Fig02_study_area.*`
- **Fig. 3** — `figures/Fig03_area_and_efficiency.*`
- **Fig. 4** — `figures/Fig04_redundancy.*`
- **Fig. 5** — `figures/Fig05_planning.*`
- **Tables 1–3** — `results/` and `tables/tables_JEM_humanized.md`

## Data sources

The analysis uses ESA WorldCover 2021 v200, GHS-BUILT-S R2023A, MOD13Q1 NDVI, and MOD11A2 daytime land-surface temperature. The included derived rasters and boundary files are the versions used in the final analysis.

## Scope

This package is the final reproducibility package. It does not include the exploratory figure variants, intermediate caches, QA/validation logs, or the manuscript formatting/verification documents from the working directory.

## Licence

Code: MIT. Derived data and figures: CC BY 4.0. See `LICENSE` and `DATA_LICENSE.md`.

