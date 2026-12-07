"""Granular, ejection-chain local search for 2E-VRPLDTW solutions.

Neighborhood proposals are represented as random-key priorities, then every
proposal is evaluated by the canonical problem evaluator. This ensures the
first-echelon truck plan, synchronization, energy, and every constraint are
recomputed together instead of filtering moves with simplified surrogates.
"""

from __future__ import annotations

import time
import numpy as np

from problem.evaluation import (
    aimfcn6_priority_features, decode, evaluate, evaluate_routes, is_strictly_feasible,
)
from .early_stopping import ParetoEarlyStopping


def select_elites(archive, rng, top_k=None):
    """Select up to ``max(3, ceil(sqrt(|archive|)))`` diverse Pareto elites."""
    if not archive:
        return []
    requested = max(3, int(np.ceil(np.sqrt(len(archive))))) if top_k is None else max(3, int(top_k))
    count = min(len(archive), requested)
    X = np.asarray([entry["x"] for entry in archive], dtype=float)
    first = int(rng.integers(len(archive)))
    chosen = [first]
    while len(chosen) < count:
        remaining = [i for i in range(len(archive)) if i not in chosen]
        dist = np.linalg.norm(X[remaining, None, :] - X[np.asarray(chosen)[None, :], :], axis=2)
        chosen.append(remaining[int(np.argmax(np.min(dist, axis=1)))])
    return [archive[i] for i in chosen]


def _customer_routes(routes, instance):
    assignments = np.full(instance.n_customers, -1, dtype=int)
    route_customers = []
    for route in routes["drone_routes"]:
        sat, *nodes = route
        cis = [int(node-instance.n_satellites) for node in nodes]
        route_customers.append(cis)
        for ci in cis:
            assignments[ci] = int(sat)
    return assignments, route_customers


def _granular_neighbors(instance, customers, k=5):
    """Build restricted customer neighborhoods from distance/TW/load fit."""
    n = instance.n_customers
    if n < 2:
        return {i: [] for i in range(n)}
    starts, ends = instance.windows[:, 0], instance.windows[:, 1]
    span = max(float(np.nanmax(ends)-np.nanmin(starts)), 1.0)
    demand_scale = max(float(np.max(instance.demand)), 1.0)
    result = {}
    for i in range(n):
        ranked = []
        a = instance.n_satellites+i
        for j in range(n):
            if i == j:
                continue
            b = instance.n_satellites+j
            distance = float(instance.drone_distance[a, b])
            window_gap = max(0.0, max(starts[i], starts[j])-min(ends[i], ends[j])) / span
            load_mismatch = abs(float(instance.demand[i]-instance.demand[j])) / demand_scale
            type_mismatch = 0.15 if instance.customer_types[i] != instance.customer_types[j] else 0.0
            ranked.append((distance + 2.0*window_gap + 0.25*load_mismatch + type_mismatch, j))
        ranked.sort(key=lambda pair: (pair[0], pair[1]))
        result[i] = [j for _, j in ranked[:min(k, len(ranked))]]
    return result


def _priority_keys(order, n):
    keys = np.empty(n, dtype=float)
    if n:
        for rank, ci in enumerate(order):
            keys[int(ci)] = (rank+0.5)/n
    return keys


def _aimfcn6_genes_for_order(order, parent, instance):
    """Project a granular/ejection order into the reference's 10 strategy genes.

    A nonnegative least-squares-style fit maps the proposed customer ranks onto
    aimFcn6's six normalized features. The sinusoidal phases and reserved tenth
    gene are varied deterministically from the proposal so separate local moves
    remain distinct candidates in DSDE's 10-dimensional decision space.
    """
    child = np.asarray(parent, dtype=float).copy()
    features = aimfcn6_priority_features(instance)
    n = len(order)
    if n == 0:
        return child
    desired = np.empty(n, dtype=float)
    for rank, customer in enumerate(order):
        desired[int(customer)] = (rank+0.5)/n
    design = np.column_stack((features, np.ones(n)))
    coefficients = np.linalg.lstsq(design, desired, rcond=None)[0][:6]
    weights = np.maximum(coefficients, 0.0)
    if not np.any(weights):
        weights = np.full(6, 1.0/6.0)
    else:
        weights /= np.sum(weights)
    logits = np.log(np.maximum(weights, 1e-12))
    logits -= np.min(logits)
    span = float(np.max(logits))
    child[:6] = logits/(span if span > 1.0 else 1.0)
    signature = sum((rank+1)*(int(customer)+1) for rank, customer in enumerate(order))
    phase = (signature % 104729)/104729.0
    child[6] = (child[6]+phase) % 1.0
    child[7] = (child[7]+1.0-phase) % 1.0
    # Gene 9 retains aimFcn6's local-search-depth role; gene 10 is reserved by
    # the MATLAB decoder and serves only to keep distinct local proposals apart.
    child[9] = ((signature*2654435761) % 104729)/104729.0
    return child


def _signature(routes):
    return tuple(tuple(int(node) for node in route) for route in routes["drone_routes"])


def _route_within_capacity(route_customers, instance):
    """Return True if a customer-index route respects drone_capacity."""
    if instance is None:
        return True
    delivery_load = sum(
        float(instance.demand[ci])
        for ci in route_customers
        if instance.customer_types[ci].strip().lower() != "pickup"
    )
    if delivery_load > instance.drone_capacity + 1e-9:
        return False
    load = delivery_load
    for ci in route_customers:
        if instance.customer_types[ci].strip().lower() == "pickup":
            load += float(instance.demand[ci])
        else:
            load -= float(instance.demand[ci])
        if load > instance.drone_capacity + 1e-9:
            return False
    return True


def _ejection_orders(route_customers, granular, max_depth=3, instance=None,
                     return_routes=False):
    """Yield flattened orders from granular links in an ejection chain.

    Each yielded order is backed by a route-level transfer: a customer moves
    into a granular neighbor's position, that neighbor is ejected to another
    granular link, and the final ejection is closed into the source route.
    """
    expected_count = sum(len(r) for r in route_customers)
    for source_idx, source in enumerate(route_customers):
        if not source:
            continue
        for ci in source:
            for target_idx, target in enumerate(route_customers):
                if target_idx == source_idx or not target:
                    continue
                for anchor in target:
                    # The first transfer is subject to the same granular
                    # relationship as every subsequent ejection link.
                    if anchor not in granular.get(int(ci), ()):
                        continue
                    routes = [list(route) for route in route_customers]
                    moving = int(ci)
                    current_target = target_idx
                    current_anchor = int(anchor)
                    for _ in range(max_depth):
                        if moving in routes[source_idx]:
                            routes[source_idx].remove(moving)
                        anchor_route = routes[current_target]
                        if current_anchor in anchor_route:
                            position = anchor_route.index(current_anchor)
                            anchor_route.pop(position)
                        else:
                            position = len(anchor_route)
                        anchor_route.insert(position, moving)
                        # The occupied anchor is ejected and becomes the next
                        # link in the chain; seek its closest granular partner
                        # on another route, yielding a real multi-customer move.
                        ejected = current_anchor
                        if ejected == moving:
                            break
                        next_options = [(r, node) for r, route in enumerate(routes)
                                        if r != current_target for node in route
                                        if node in granular.get(ejected, ())]
                        if not next_options or _ == max_depth - 1:
                            # Close the chain by reinserting the last ejected
                            # customer into the source route.
                            routes[source_idx].append(ejected)
                            flat = [node for route in routes for node in route]
                            if (len(flat) == expected_count
                                    and len(set(flat)) == expected_count
                                    and all(_route_within_capacity(r, instance) for r in routes)):
                                yield (flat, [list(r) for r in routes]) if return_routes else flat
                            break
                        current_target, current_anchor = next_options[0]
                        moving = ejected


def _iter_proposals(route_customers, granular, order, instance):
    """Lazily yield (candidate_order, candidate_kind, target_routes) on demand."""
    for candidate_order, target_routes in _ejection_orders(
            route_customers, granular, max_depth=3, instance=instance,
            return_routes=True):
        if len(candidate_order) == instance.n_customers:
            yield candidate_order, "ejection_chain", target_routes
    # Use granular links to open transfers when the decoded plan currently
    # has one sortie or a chain could not be formed between distinct routes.
    for ci in order:
        for cj in granular.get(ci, ()):
            moved = [v for v in order if v != ci]
            pos = moved.index(cj) if cj in moved else len(moved)
            moved.insert(pos, ci)
            yield moved, "granular", None


def generate_neighbors(archive, instance, rng, top_k=None, *, max_evaluations=8,
                       use_es=False, strict_instance=None):
    """Run EGECS proposals and return their canonical evaluation results.

    The cap is an evaluation budget: each returned candidate has had exactly
    one call to ``problem.evaluate``. When local Pareto ES is enabled, the
    neighborhood walk stops once it discovers three newly evaluated,
    distinct feasible nondominated objective coordinates; seed elites do not
    count toward the threshold.
    """
    if not archive or max_evaluations <= 0:
        return {"candidates": [], "candidates_generated": 0, "evaluations": 0,
                "granular_candidates": 0, "ejection_chain_candidates": 0,
                "decoder_calls": 0, "rejected_proposals": 0,
                "inner_simulations": 0, "local_runtime_sec": 0.0,
                "stopped_early": False, "stop_reason": None, "local_front": []}
    t0 = time.perf_counter()
    stopper = ParetoEarlyStopping() if use_es else None
    existing_points = [e["obj"] for e in archive if "obj" in e]
    candidates, local = [], []
    seen = set()
    decoder_calls = 0
    rejected_proposals = 0
    inner_simulations = 0
    elites = select_elites(archive, rng, top_k)
    for elite in elites:
        parent = np.asarray(elite["x"], dtype=float)
        decoded = decode(parent, instance)
        decoder_calls += 1
        _, route_customers = _customer_routes(decoded, instance)
        granular = _granular_neighbors(instance, [i for r in route_customers for i in r])
        order = [ci for route in route_customers for ci in route]

        # ES counts only newly evaluated local candidates. Existing archive
        # elites seed the moves but never count as newly discovered options.
        for candidate_order, candidate_kind, target_routes in _iter_proposals(
                route_customers, granular, order, instance):
            if len(candidates) >= max_evaluations:
                break
            child = (_aimfcn6_genes_for_order(candidate_order, parent, instance)
                     if parent.size == 10 else
                     _priority_keys(candidate_order, instance.n_customers))
            key = np.round(child, 10).tobytes()
            if key in seen or np.array_equal(child, parent):
                rejected_proposals += 1
                continue
            seen.add(key)
            # A projected 10-gene aimFcn6 strategy can map back to its parent
            # phenotype. Such a proposal is not a physical route move and
            # must not enter the EGECS candidate set or local ES count.
            candidate_routes = decode(child, instance)
            decoder_calls += 1
            if _signature(candidate_routes) == _signature(decoded):
                rejected_proposals += 1
                continue
            if target_routes is not None:
                _, decoded_cust_routes = _customer_routes(candidate_routes, instance)
                flat_decoded = [c for r in decoded_cust_routes for c in r]
                flat_target = [c for r in target_routes for c in r]
                if sorted(flat_decoded) != sorted(flat_target):
                    rejected_proposals += 1
                    continue
            # Complete evaluation recomputes all satellites, truck tours,
            # delivery loads, arrival/sigma synchronization, battery and TW CV.
            result = evaluate(child, instance)
            inner_simulations += 1
            candidate = {"x": child, "result": result,
                         "obj": np.asarray([result["f1"], result["f2"]]),
                         "CV": float(result["CV"]),
                         "parent_routes": _signature(decoded),
                         "candidate_routes": _signature(candidate_routes)}
            candidates.append(candidate)
            if candidate_kind == "ejection_chain":
                candidate["kind"] = "ejection_chain"
            else:
                candidate["kind"] = "granular"
            if stopper is not None:
                if strict_instance is not None and strict_instance is not instance:
                    strict_res = evaluate_routes(candidate_routes["drone_paths"], strict_instance)
                    if is_strictly_feasible(strict_res):
                        local.append(strict_res)
                else:
                    local.append(result)
            if stopper and stopper.should_stop(local, existing_points=existing_points):
                return {"candidates": candidates, "candidates_generated": len(candidates),
                        "evaluations": len(candidates),
                        "granular_candidates": sum(c["kind"] == "granular" for c in candidates),
                        "ejection_chain_candidates": sum(c["kind"] == "ejection_chain" for c in candidates),
                        "decoder_calls": decoder_calls,
                        "rejected_proposals": rejected_proposals,
                        "inner_simulations": inner_simulations,
                        "local_runtime_sec": time.perf_counter() - t0,
                        "stopped_early": True,
                        "stop_reason": "3 new unique feasible nondominated local objective points found",
                        "local_front": stopper.nondominated_points(local, existing_points=existing_points).tolist()}
        if len(candidates) >= max_evaluations:
            break
    return {"candidates": candidates, "candidates_generated": len(candidates),
            "evaluations": len(candidates),
            "granular_candidates": sum(c["kind"] == "granular" for c in candidates),
            "ejection_chain_candidates": sum(c["kind"] == "ejection_chain" for c in candidates),
            "decoder_calls": decoder_calls,
            "rejected_proposals": rejected_proposals,
            "inner_simulations": inner_simulations,
            "local_runtime_sec": time.perf_counter() - t0,
            "stopped_early": False, "stop_reason": None,
            "local_front": (stopper.nondominated_points(local, existing_points=existing_points).tolist() if stopper else [])}
