"""Link E11 to existing E10 evidence and record the supplement delivery manifest."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "results" / "context_portfolios"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    groups = pd.read_csv(ROOT / "data" / "results" / "core" / "overlap_groups.csv")
    groups[["Patch_ID", "overlap_group"]].sort_values("Patch_ID").to_csv(
        OUT / "selected_urtz_ids.csv", index=False)
    marginal = pd.read_csv(OUT / "e11_conditional_marginals.csv")
    e10_path = ROOT / "data" / "results" / "core" / "e10_mechanism_patch.csv"
    mechanism = pd.read_csv(e10_path)
    mechanism = mechanism[mechanism.pair == "L2+L4"]
    link = marginal[(marginal.level == "L2") & (marginal.context == "L4")].merge(
        mechanism[["Patch_ID", "observed_duplicate", "observed_emergent"]], on="Patch_ID", validate="one_to_one")
    link["loss_of_standalone_gain"] = link.standalone_gain - link.conditional_gain
    reverse = marginal[(marginal.level == "L4") & (marginal.context == "L2")].set_index("Patch_ID")
    reverse_loss = reverse.standalone_gain - reverse.conditional_gain
    assert np.max(np.abs(link.loss_of_standalone_gain - link.Patch_ID.map(reverse_loss))) < 1e-12
    link.to_csv(OUT / "e11_e10_context_link.csv", index=False)
    group = link.groupby("overlap_group")[["loss_of_standalone_gain", "observed_duplicate", "observed_emergent"]].mean()
    group.to_csv(OUT / "e11_e10_context_link_groups.csv")
    association = {
        "n_urtz": len(link), "n_groups": len(group),
        "spearman_group_mean_context_loss_vs_E10_duplicate": float(spearmanr(group.loss_of_standalone_gain, group.observed_duplicate).statistic),
        "interpretation": "Descriptive link within the same graph data; E11 uses the empty background and E10 averages backgrounds. Not independent validation or a causal test.",
        "source": e10_path.relative_to(ROOT).as_posix(), "source_sha256": sha256(e10_path),
    }
    (OUT / "e11_e10_context_link_summary.json").write_text(json.dumps(association, indent=2), encoding="utf-8")
    print(json.dumps(association, indent=2))



if __name__ == "__main__":
    main()
