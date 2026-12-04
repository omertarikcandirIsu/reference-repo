"""Elite-guided exploration for the 2E-VRPLDTW genotype."""

from __future__ import annotations

import numpy as np

from problem.evaluation import POWER_C, decode


def select_elites(archive, rng, top_k=None):
    """Choose a diverse subset of feasible Pareto archive members.

    ``top_k`` follows the requested lower bound of three when the archive is
    large enough; small archives naturally contribute all available members.
    Decision-space max-min selection preserves distinct random-key patterns.
    """
    if not archive:
        return []
    requested = max(3, int(np.ceil(np.sqrt(len(archive))))) if top_k is None else max(3, int(top_k))
    count = min(len(archive), requested)
    chosen = [int(rng.integers(len(archive)))]
    X = np.asarray([entry["x"] for entry in archive], dtype=float)
    while len(chosen) < count:
        remaining = [i for i in range(len(archive)) if i not in chosen]
        distance = np.linalg.norm(X[remaining, None, :] - X[np.asarray(chosen)[None, :], :], axis=2)
        chosen.append(remaining[int(np.argmax(np.min(distance, axis=1)))])
    return [archive[i] for i in chosen]


def generate_neighbors(archive, instance, rng, top_k=None):
    """Return customer-swap and satellite/route-transfer candidate genotypes."""
    candidates = []
    for elite in select_elites(archive, rng, top_k):
        parent = np.asarray(elite["x"], dtype=float)
        # Customer-order neighborhood: exchange two random-key positions.
        if len(parent) > 1:
            child = parent.copy()
            a, b = rng.choice(len(parent), size=2, replace=False)
            child[a], child[b] = child[b], child[a]
            if not np.array_equal(child, parent): candidates.append(child)

        # Route-transfer neighborhood: move one customer's key into another
        # satellite option's random-key interval, retaining the customer order
        # neighborhood encoding used by problem.decode.
        decoded = decode(parent, instance)
        current = np.full(instance.n_customers, -1, dtype=int)
        for route in decoded["drone_routes"]:
            sat, *customers = route
            for node in customers:
                current[node-instance.n_satellites] = sat
        transferable = []
        for ci in range(instance.n_customers):
            distances = instance.drone_distance[:instance.n_satellites,
                                                instance.n_satellites + ci]
            feasible = []
            for s in np.argsort(distances, kind="stable"):
                flight = distances[s] / instance.drone_speed
                e = 2 * POWER_C * (5 + instance.demand[ci]) ** 1.5 * flight
                if (instance.demand[ci] <= instance.drone_capacity
                        and e <= instance.battery
                        and flight * 60 <= np.diff(instance.windows[ci])[0]):
                    feasible.append(int(s))
            if len(feasible) > 1:
                transferable.append((ci, feasible))
        if transferable:
            ci, feasible = transferable[int(rng.integers(len(transferable)))]
            old = current[ci]
            other = [s for s in feasible if s != old]
            target = other[int(rng.integers(len(other)))]
            rank = feasible.index(target)
            child = parent.copy()
            child[ci] = (rank + 0.5) / len(feasible)
            candidates.append(child)
    return candidates
