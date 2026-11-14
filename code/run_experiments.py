"""Named entry points for the experiments included in this submission set."""
import argparse
from pathlib import Path
import subprocess
import sys

STAGES = {
    "inputs": "00_check_inputs_and_build_overlap_groups.py",
    "graphs": "01_build_patch_graphs_and_exact_coalitions.py",
    "contributions": "02_summarize_reconnection_and_shapley.py",
    "matched-null": "03_run_area_matched_label_null.py",
    "graph-sensitivity": "04_run_graph_definition_sensitivity.py",
    "null-sensitivity": "05_run_matched_null_across_graph_definitions.py",
    "patch-loss": "06_compute_single_patch_connectivity_loss.py",
    "patch-removal": "07_compare_targeted_and_random_patch_removal.py",
    "interactions": "08_compute_pairwise_shapley_interactions.py",
    "graph-transfer": "09_test_frozen_portfolios_on_held_out_graphs.py",
    "decomposition": "10_decompose_duplicate_and_emergent_reconnection.py",
    "portfolios": "11_compare_standalone_and_conditional_portfolios.py",
    "portfolio-summary": "12_summarize_and_validate_portfolio_results.py",
    "context-link": "13_link_conditional_class_gains_to_reconnection_decomposition.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--list", action="store_true")
    args, extra = parser.parse_known_args()
    if args.list or not args.stage:
        for name, filename in STAGES.items():
            print(f"{name:20} {filename}")
        return
    if extra and extra[0] == "--":
        extra = extra[1:]
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(Path(__file__).parent / STAGES[args.stage]), *extra], check=True)


if __name__ == "__main__":
    main()
