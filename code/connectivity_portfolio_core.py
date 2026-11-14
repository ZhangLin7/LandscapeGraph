"""Fixed-core component accounting for budgeted node-deletion portfolios.

Core weights are normalized once before any deletion. Non-core deletion never
changes that denominator. Numba is an optional accelerator, not an estimator.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

try:
    from numba import njit
    ACCELERATOR = "numba"
except ImportError:
    ACCELERATOR = "python"
    def njit(*args, **kwargs):
        return lambda function: function


@njit(cache=True)
def articulation_losses(indptr, indices, weight, removed):
    """All conditional single-node losses, in O(V+E), for non-core deletion."""
    n = len(weight)
    discovery = np.full(n, -1, np.int64)
    low = np.full(n, -1, np.int64)
    parent = np.full(n, -1, np.int64)
    component = np.full(n, -1, np.int64)
    subtree = weight.copy()
    separated = np.zeros(n)
    separated_sq = np.zeros(n)
    totals = np.zeros(n)
    stack = np.empty(n, np.int64)
    positions = np.empty(n, np.int64)
    time = 0
    nc = 0
    for root in range(n):
        if removed[root] or discovery[root] >= 0:
            continue
        discovery[root] = time
        low[root] = time
        component[root] = nc
        time += 1
        depth = 0
        stack[0] = root
        positions[0] = indptr[root]
        while depth >= 0:
            node = stack[depth]
            pos = positions[depth]
            if pos < indptr[node + 1]:
                other = indices[pos]
                positions[depth] += 1
                if removed[other]:
                    continue
                if discovery[other] < 0:
                    parent[other] = node
                    discovery[other] = time
                    low[other] = time
                    component[other] = nc
                    time += 1
                    depth += 1
                    stack[depth] = other
                    positions[depth] = indptr[other]
                elif other != parent[node] and discovery[other] < low[node]:
                    low[node] = discovery[other]
            else:
                depth -= 1
                p = parent[node]
                if p >= 0:
                    subtree[p] += subtree[node]
                    if low[node] < low[p]:
                        low[p] = low[node]
                    if low[node] >= discovery[p]:
                        separated[p] += subtree[node]
                        separated_sq[p] += subtree[node] * subtree[node]
        totals[nc] = subtree[root]
        nc += 1
    baseline = 0.0
    for c in range(nc):
        baseline += totals[c] * totals[c]
    loss = np.zeros(n)
    for i in range(n):
        if removed[i]:
            continue
        total = totals[component[i]]
        remainder = max(0.0, total - weight[i] - separated[i])
        loss[i] = max(0.0, total * total - separated_sq[i] - remainder * remainder)
    return loss, baseline


def compact_graph(path: Path):
    with np.load(path) as z:
        retained = (z["node_level"] <= 5) & (z["node_area_m2"] >= 1000.0)
        original = np.flatnonzero(retained)
        remap = np.full(len(retained), -1, np.int32)
        remap[original] = np.arange(len(original), dtype=np.int32)
        u, v = z["edge_u"], z["edge_v"]
        contacts = z["edge_cardinal_contacts"] + z["edge_diagonal_contacts"]
        keep = retained[u] & retained[v] & (contacts >= 1)
        u, v = remap[u[keep]], remap[v[keep]]
        level = z["node_level"][original]
        area = z["node_area_m2"][original]
    adj = sparse.coo_matrix((np.ones(2*len(u), np.uint8),
                            (np.r_[u, v], np.r_[v, u])),
                           shape=(len(original), len(original))).tocsr()
    adj.sort_indices()
    weight = np.where(level == 1, area, 0.0)
    weight /= weight.sum()
    return adj, level, area, original, weight


def core_partition(adj, weight, removed):
    keep = ~removed
    _, labels = connected_components(adj[keep][:, keep], directed=False)
    return labels[weight[keep] > 0]


def partition_value(labels, core_weight):
    return float(np.square(np.bincount(labels, weights=core_weight)).sum())


def meet_partition(left, right):
    # Intersection of equivalence relations; an arbitrary number of partitions
    # is handled by successive intersections, without constructing O(n^2) pairs.
    code = left.astype(np.int64) * (int(right.max(initial=0)) + 1) + right
    return np.unique(code, return_inverse=True)[1].astype(np.int32)


def choose_node(loss, area, original, candidate, removed, remaining):
    eligible = np.flatnonzero(candidate & ~removed & (loss > 1e-15)
                             & (area <= remaining + 1e-8))
    if len(eligible) == 0:
        return -1
    density = loss[eligible] / area[eligible]
    rank = np.lexsort((original[eligible], -loss[eligible], -density))
    return int(eligible[rank[0]])


def portfolio_curve(adj, level, area, original, weight, budgets, conditional):
    removed = np.zeros(len(level), bool)
    initial_loss, baseline = articulation_losses(adj.indptr, adj.indices, weight, removed)
    current_loss = initial_loss.copy()
    candidate = level > 1
    total_area = float(area[candidate].sum())
    used = 0.0
    selected = []
    steps = []
    results = []
    initial_labels = core_partition(adj, weight, removed)
    meet = initial_labels.copy()
    core_weight = weight[weight > 0]
    solo_sum = 0.0
    path_loss = 0.0
    max_scipy_error = 0.0
    for budget in budgets:
        capacity = float(budget) * total_area
        while True:
            node = choose_node(current_loss, area, original, candidate, removed, capacity-used)
            if node < 0:
                break
            step_loss = float(current_loss[node]) if conditional else np.nan
            removed[node] = True
            used += float(area[node])
            selected.append(node)
            solo_sum += float(initial_loss[node])
            if initial_loss[node] > 1e-15:
                single = np.zeros(len(level), bool)
                single[node] = True
                meet = meet_partition(meet, core_partition(adj, weight, single))
            if conditional:
                path_loss += step_loss
                current_loss, _ = articulation_losses(adj.indptr, adj.indices, weight, removed)
            steps.append({"original_node_index": int(original[node]), "level": int(level[node]),
                          "area_m2": float(area[node]), "solo_loss": float(initial_loss[node]),
                          "conditional_step_loss": step_loss, "selected_at_budget": float(budget)})
        joint = baseline - partition_value(core_partition(adj, weight, removed), core_weight)
        union = baseline - partition_value(meet, core_weight)
        duplicate = solo_sum - union
        emergent = joint - union
        if conditional:
            max_scipy_error = max(max_scipy_error, abs(path_loss-joint))
        results.append({"budget_share": float(budget), "baseline_CorePC": baseline,
                        "joint_loss": joint, "solo_loss_sum": solo_sum,
                        "union_solo_loss": union, "duplicate_loss": duplicate,
                        "emergent_loss": emergent, "used_area_m2": used,
                        "area_cap_m2": capacity, "used_budget_fraction": used/capacity,
                        "selected_count": len(selected),
                        "initially_zero_selected_count": int(np.sum(initial_loss[selected] <= 1e-15)),
                        "decomposition_error": abs(solo_sum-joint-(duplicate-emergent))})
    return results, steps, initial_loss, max_scipy_error
