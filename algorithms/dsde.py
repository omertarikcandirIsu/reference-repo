"""Dynamic niche, constraint-domination differential evolution (DSDE).

The loop follows Algorithm 1's evaluate -> DCR -> DSDN-CDP environmental
selection cycle. All objectives and CV values come from ``problem.evaluate``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from time import perf_counter
import numpy as np

from metrics.hv import normalized_hypervolume_2d
from problem.evaluation import (POWER_C, evaluate, instance_at_fe,
                               evaluate_routes, is_strictly_feasible,
                               objective_normalization_upper)
from .egecs import generate_neighbors


@dataclass
class DSDE:
    population_size: int = 24
    generations: int = 20
    seed: int | None = None
    cr: float = 1.0
    f: float = 0.5
    reference: tuple[float, float] | None = None
    use_egecs: bool = False
    use_es: bool = False
    early_stopping_window: int = 8
    early_stopping_threshold: float = 0.00005
    maturity_fraction: float = 0.60
    max_fe: int | None = None
    on_event: object | None = None

    def run(self, instance):
        return run_dsde(instance, self.population_size, self.generations,
                        self.seed, self.cr, self.f, self.reference,
                        use_egecs=self.use_egecs, use_es=self.use_es,
                        early_stopping_window=self.early_stopping_window,
                        early_stopping_threshold=self.early_stopping_threshold,
                        maturity_fraction=self.maturity_fraction, max_fe=self.max_fe,
                        on_event=self.on_event)


def _evaluate(X, instance):
    results = [evaluate(x, instance) for x in X]
    return (np.asarray([[r["f1"], r["f2"]] for r in results]),
            np.asarray([r["CV"] for r in results]), results)


def _constraint_parts(results):
    """Return hard (capacity/battery) and soft (time-window) CV columns."""
    hard, soft = [], []
    for result in results:
        constraints = result.get("constraints", {})
        hard.append(float(constraints.get("truck_capacity", 0.0)
                          + constraints.get("drone_capacity", 0.0)
                          + constraints.get("battery", 0.0)
                          + constraints.get("customer_coverage", 0.0)
                          + constraints.get("route_closure", 0.0)))
        soft.append(float(constraints.get("time_window", 0.0)))
    return np.column_stack((hard, soft)) if results else np.empty((0, 2))


def _niche_radius(progress, dimension, sigma):
    """Article Eq. (50): U-shaped dynamic radius with adaptive sigma."""
    mu = 0.5
    if sigma <= 0:
        # sigma starts at zero in the PlatEMO implementation; its limiting
        # Gaussian is zero away from the midpoint (and therefore large radius).
        gaussian = 1.0 if abs(progress-mu) < 1e-12 else 0.0
    else:
        gaussian = np.exp(-((progress-mu)**2)/(2.0*sigma**2))
    return float(max(1, dimension)**(1.0/3.0) * (1.0-gaussian))


def _sigmoid_hde_parameters(fe, max_fe):
    """Sigmoid eta/beta schedule used by Ca1_23_15_TW.Evaluation."""
    if max_fe <= 0:
        return 0.0, 1.0, 0.0
    ratio = 1.0 + np.exp(-15.0*((float(fe)/(0.8*max_fe))-0.5))
    y = 0.5-0.5/ratio
    if fe > 0.8*max_fe:
        y = 0.0
    eta = float(1.0-1.0/ratio)
    beta = float(1.0-y)
    return eta, beta, float(y)


def _guide_decisions(X, elite, fe, max_fe, rng):
    """Apply the reference's two sigmoid-controlled decision adjustments."""
    X = np.asarray(X, dtype=float).copy()
    if not len(X):
        eta, beta, y = _sigmoid_hde_parameters(fe, max_fe)
        return X, eta, beta, y
    eta, beta, y = _sigmoid_hde_parameters(fe, max_fe)
    count = int(round(len(X)*eta))
    order = rng.permutation(len(X))
    method1, method2 = order[:count], order[count:]
    if len(method1):
        perturbation = rng.random((len(method1), X.shape[1]))-0.5
        X[method1] += eta*perturbation*(np.asarray(elite)-0.5)
    if len(method2):
        difference = np.asarray(elite)-X[method2]
        X[method2] += beta*np.abs(difference)*difference
    X = np.clip(X, 0.0, 1.0)
    row_min = np.min(X, axis=1, keepdims=True)
    row_span = np.max(X, axis=1, keepdims=True)-row_min
    X = np.divide(X-row_min, row_span, out=np.zeros_like(X), where=row_span > 0.0)
    return X, eta, beta, y


def _tournament_mating(cv, rng):
    """Binary tournament over the summed constraint violation."""
    cv = np.asarray(cv, dtype=float)
    n = len(cv)
    contenders = rng.integers(0, n, size=(n, 2))
    winners = np.where(cv[contenders[:, 0]] <= cv[contenders[:, 1]],
                       contenders[:, 0], contenders[:, 1])
    return winners


def _neighbor_indices(obj, mating, zmin, rng, neighborhood_size=10):
    """Choose two parents from each mating member's objective-angle neighbors."""
    selected_obj = np.asarray(obj, dtype=float)[mating]
    shifted = selected_obj-np.asarray(zmin, dtype=float)
    norms = np.linalg.norm(shifted, axis=1, keepdims=True)
    normalized = np.divide(shifted, norms, out=np.zeros_like(shifted), where=norms > 0.0)
    cosine = normalized@normalized.T
    cosine -= 3.0*np.eye(len(mating))
    k = min(max(2, int(neighborhood_size)), len(mating))
    neighbors = np.argsort(-cosine, axis=1, kind="stable")[:, :k]
    parents = np.empty((len(mating), 2), dtype=int)
    for i, row in enumerate(neighbors):
        parents[i] = rng.choice(row, size=2, replace=len(row) < 2)
    return parents


def _dcr(cv, generation, generations, epsilon0=None):
    """Quadratic DCR for flexible constraints only (Eq. 46 / Algorithm 1).

    ``cv`` can be the initial time-window violation vector for the old API or
    an explicit epsilon0 scalar. Hard capacity and battery constraints never
    enter this tolerance.
    """
    if epsilon0 is None:
        epsilon0 = float(np.max(np.asarray(cv, dtype=float), initial=0.0))
    t_max = max(1, int(generations))
    t = max(0, int(generation))
    if t >= 0.8 * t_max:
        return 0.0
    return float(epsilon0 * (1.0 - t / t_max) ** 2)


def _dominates(i, j, obj, mandatory, flexible, eps):
    """Mandatory-first epsilon CDP, followed by objective Pareto dominance."""
    mi, mj = mandatory[i], mandatory[j]
    if mi > 0 or mj > 0:
        if mi != mj:
            return mi < mj
        return bool(np.all(obj[i] <= obj[j]) and np.any(obj[i] < obj[j]))
    fi, fj = flexible[i] <= eps, flexible[j] <= eps
    if fi and not fj:
        return True
    if fj and not fi:
        return False
    if not fi and not fj:
        return flexible[i] < flexible[j]
    return bool(np.all(obj[i] <= obj[j]) and np.any(obj[i] < obj[j]))


def _fronts(obj, mandatory, flexible, eps, X=None, niche_radius=np.inf):
    """DSDN-CDP fronts: CDP dominance is active only inside N(R)."""
    n = len(mandatory)
    dominates = [[] for _ in range(n)]
    count = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if X is not None and np.linalg.norm(X[i] - X[j]) >= niche_radius:
                continue
            if _dominates(i, j, obj, mandatory, flexible, eps): dominates[i].append(j); count[j] += 1
            elif _dominates(j, i, obj, mandatory, flexible, eps): dominates[j].append(i); count[i] += 1
    current = np.flatnonzero(count == 0).tolist()
    result = []
    while current:
        result.append(current)
        nxt = []
        for i in current:
            for j in dominates[i]:
                count[j] -= 1
                if count[j] == 0: nxt.append(j)
        current = nxt
    return result


def _select(X, obj, cv, n, eps, n_r, niche_radius=np.inf, constraint_parts=None):
    """Nondominated selection with decision-space nearest-neighbor niching."""
    cv = np.asarray(cv, dtype=float)
    parts = np.asarray(constraint_parts if constraint_parts is not None else cv)
    if parts.ndim == 1:
        mandatory, flexible = np.zeros_like(parts), parts
    else:
        mandatory, flexible = parts[:, 0], parts[:, 1]
    chosen = []
    for front in _fronts(obj, mandatory, flexible, eps, X, niche_radius):
        if len(chosen) + len(front) <= n:
            chosen.extend(front)
            continue
        candidates = list(front)
        # Normalize distance per decision coordinate, then use the dynamic
        # N_R-th neighbor radius to favor underrepresented decision regions.
        scale = np.ptp(X, axis=0); scale[scale == 0] = 1.0
        while candidates and len(chosen) < n:
            pool = chosen + candidates
            if len(pool) <= 1:
                chosen.extend(candidates[:n-len(chosen)]); break
            dist = np.linalg.norm((X[candidates, None, :] - X[np.asarray(pool)[None, :], :]) / scale, axis=2)
            for k, idx in enumerate(candidates):
                dist[k, np.asarray(pool) == idx] = np.inf
            neighbor_dist = np.sort(dist, axis=1)
            radius = neighbor_dist[:, min(max(n_r-1, 0), neighbor_dist.shape[1]-1)]
            best = int(np.argmax(radius))
            chosen.append(candidates.pop(best))
        break
    return np.asarray(chosen[:n], dtype=int)


def _offspring(X, obj, cv, eps, gen, generations, rng, cr, scale,
               constraint_parts=None, zmin=None):
    """PlatEMO-style tournament + objective-neighbor DE/current-to-rand.

    ``epsilon`` is used by environmental selection; mating tournaments use
    total CV as in DSDE.m, then the two differential parents are sampled from
    objective-angle neighbors.
    """
    n, dim = X.shape
    mating = _tournament_mating(cv, rng)
    zmin = np.min(obj, axis=0) if zmin is None else np.asarray(zmin, dtype=float)
    neighbors = _neighbor_indices(obj, mating, zmin, rng)
    parent1 = X[mating]
    parent2 = X[mating[neighbors[:, 0]]]
    parent3 = X[mating[neighbors[:, 1]]]
    mutant = parent1 + scale * (parent2-parent3)
    mask = rng.random((n, dim)) < cr
    # OperatorDE.m does not force one coordinate to cross.
    trial = np.where(mask, mutant, parent1)
    trial = np.clip(trial, 0.0, 1.0)
    # Polynomial mutation, eta_m=20 and per-coordinate probability 1/D.
    mutate = rng.random((n, dim)) < (1.0/max(1, dim))
    u = rng.random((n, dim))
    lower_delta = trial
    upper_delta = 1.0-trial
    delta = np.where(
        u <= 0.5,
        (2*u+(1-2*u)*(1-lower_delta)**21)**(1.0/21.0)-1.0,
        1.0-(2*(1-u)+2*(u-0.5)*(1-upper_delta)**21)**(1.0/21.0))
    trial = np.where(mutate, np.clip(trial+delta, 0.0, 1.0), trial)
    return trial


def _update_archive(entries, capacity):
    """Keep a feasible nondominated archive capped with reference niche pruning."""
    unique = []
    seen_x = set()
    for entry in entries:
        key = np.asarray(entry["x"], dtype=np.float64).tobytes()
        if key not in seen_x:
            seen_x.add(key)
            unique.append(entry)
    if not unique:
        return []
    obj = np.asarray([e["obj"] for e in unique], dtype=float)
    keep = [i for i, point in enumerate(obj) if not np.any(
        np.all(obj <= point, axis=1) & np.any(obj < point, axis=1))]
    unique = [unique[i] for i in keep]
    if len(unique) <= capacity:
        return unique
    values = np.asarray([e["obj"] for e in unique], dtype=float)
    lo, hi = values.min(axis=0), values.max(axis=0)
    scaled = (values-lo)/np.where(hi > lo, hi-lo, 1.0)
    distances = np.linalg.norm(scaled[:, None, :]-scaled[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    while len(unique) > capacity:
        d = np.sort(distances, axis=1)
        radius = d[:, min(2, d.shape[1]-1)]
        score = 1.0-np.prod(np.minimum(d/max(float(np.mean(radius)), 1e-12), 1.0), axis=1)
        remove = int(np.argmax(score))
        unique.pop(remove)
        distances = np.delete(np.delete(distances, remove, axis=0), remove, axis=1)
    return unique


def _archive_entry(x, result):
    decision = np.asarray(x, dtype=np.float64)
    return {"id": hashlib.sha1(decision.tobytes()).hexdigest()[:12],
            "x": decision.copy(), "obj": np.asarray([result["f1"], result["f2"]]),
            "result": result}


def _strict_route_evaluation(result, instance):
    """Re-evaluate a fixed physical plan against the original instance."""
    paths = result.get("routes", {}).get("drone_paths", [])
    return evaluate_routes(paths, instance) if paths else None


def _strict_archive_candidates(X, results, instance):
    """Validate candidate phenotypes under original windows and hard limits."""
    strict_results = []
    entries = []
    for x, result in zip(X, results):
        strict_result = _strict_route_evaluation(result, instance)
        if strict_result is None:
            continue
        strict_results.append(strict_result)
        if is_strictly_feasible(strict_result):
            entries.append(_archive_entry(x, strict_result))
    return strict_results, entries


def _live_route(result, instance):
    """Serialize exact evaluated truck/drone routes and synchronized steps."""
    routes = result["routes"]
    nodes = []

    def add_node(node_id, kind, label, xy):
        nodes.append({"id": node_id, "type": kind, "kind": kind, "label": label,
                      "x": float(xy[1]), "y": float(xy[0])})

    for i, xy in enumerate(instance.depot_xy):
        add_node(f"D{i}", "depot", f"Depot {i+1}", xy)
    for i, xy in enumerate(instance.satellite_xy):
        add_node(f"S{i}", "satellite", f"Satellite {i+1}", xy)
    for i, xy in enumerate(instance.customer_xy):
        add_node(f"C{i}", "customer", f"Customer {i+1}", xy)

    edges, truck_paths, drone_paths, rotation_steps = [], [], [], []
    step_no = 0
    node_labels = {node["id"]: node["label"] for node in nodes}
    d_count, s_count = instance.n_depots, instance.n_satellites

    def add_step(vehicle, route_index, node_id, from_id=None, distance=0.0,
                 travel=0.0, wait=0.0, wait_at=None, load=0.0, battery=None,
                 action=None, **details):
        nonlocal step_no
        step_no += 1
        rotation_steps.append({
            "step": step_no, "vehicle": vehicle, "route_index": route_index,
            "node_id": node_id, "node_name": node_labels[node_id],
            "from_node_id": from_id, "distance_km": float(distance),
            "travel_time_min": float(travel), "wait_min": float(wait),
            "wait_at": wait_at, "load_kg": float(load),
            "battery_remaining": None if battery is None else float(battery),
            "action": action, **details,
        })

    truck_tours = routes.get("truck_tours", [])
    for tour in truck_tours:
        depot = int(tour["depot"])
        satellites = list(tour["satellites"])
        if not satellites:
            continue
        path = [f"D{depot}", *[f"S{s}" for s in satellites], f"D{depot}"]
        truck_paths.append(path)
        route_index = len(truck_paths)
        for a, b in zip(path, path[1:]):
            edges.append({"from": a, "to": b, "kind": "truck", "route_index": route_index})
        current_load = float(tour.get("load", 0.0))
        current_time = float(tour.get("start_time", 0.0))
        add_step("truck", route_index, path[0], load=current_load,
                 load_before_kg=current_load, load_after_kg=current_load,
                 remaining_capacity_kg=max(0.0, instance.truck_capacity-current_load),
                 arrival_time_min=current_time, departure_time_min=current_time)
        stops = iter(tour.get("stops", []))
        current = path[0]
        for target in path[1:]:
            a_idx = int(current[1:]) if current.startswith("D") else d_count+int(current[1:])
            b_idx = int(target[1:]) if target.startswith("D") else d_count+int(target[1:])
            distance = float(instance.truck_distance[a_idx, b_idx])
            travel = 60.0*distance/instance.truck_speed
            if target.startswith("S"):
                sat = int(target[1:])
                stop = next(stops, {})
                arrival = float(stop.get("arrival_time", current_time+travel))
                load_before = float(stop.get("load_before", current_load))
                dropped = float(stop.get("delivery_drop", 0.0))
                load_after = float(stop.get("load_after", max(0.0, load_before-dropped)))
                sigma = float(instance.service[sat])
                departure = arrival+sigma
                add_step("truck", route_index, target, current, distance, travel,
                         load=load_before, action="Satellite drop" if dropped else "Satellite visit",
                         load_before_kg=load_before, load_after_kg=load_after,
                         delivery_drop_kg=dropped,
                         remaining_capacity_kg=max(0.0, instance.truck_capacity-load_after),
                         arrival_time_min=arrival, satellite_service_min=sigma,
                         departure_time_min=departure, satellite_ready_time_min=arrival+sigma)
                current_load, current_time = load_after, departure
            else:
                arrival = current_time+travel
                add_step("truck", route_index, target, current, distance, travel,
                         load=current_load, action="Depot return",
                         load_before_kg=current_load, load_after_kg=current_load,
                         remaining_capacity_kg=max(0.0, instance.truck_capacity-current_load),
                         arrival_time_min=arrival, departure_time_min=arrival)
                current_time = arrival
            current = target

    physical_paths = routes.get("drone_paths", [])
    route_details = result.get("drone_route_details", routes.get("drone_route_details", []))
    drone_customer_routes = routes.get("drone_routes", [])
    for route_index, route in enumerate(drone_customer_routes, start=1):
        if len(route) < 2:
            continue
        physical = physical_paths[route_index-1] if route_index-1 < len(physical_paths) else route
        path = [f"S{int(physical[0])}"]
        path.extend(f"C{int(node)-s_count}" for node in physical[1:-1])
        if len(physical) > len(route):
            path.append(f"S{int(physical[-1])}")
        else:
            final_customer = int(route[-1])
            recovery = int(np.argmin(instance.drone_distance[final_customer, :s_count]))
            path.append(f"S{recovery}")
        drone_paths.append(path)
        for a, b in zip(path, path[1:]):
            edges.append({"from": a, "to": b, "kind": "drone", "route_index": route_index})
        # evaluate_routes keeps route_details indexed by the decoder's
        # one-based route_index (slot zero is intentionally unused).
        detail = (route_details[route_index]
                  if route_index < len(route_details) and route_details[route_index]
                  else route_details[route_index-1]
                  if route_index-1 < len(route_details) and route_details[route_index-1]
                  else {})
        departure = float(detail.get("departure_time", 0.0))
        launch_sat = int(route[0])
        ready_list = routes.get("satellite_ready", [0.0]*s_count)
        satellite_ready = float(ready_list[launch_sat])
        launch_wait = max(0.0, departure-satellite_ready)
        initial_load = float(detail.get("initial_delivery_load", 0.0))
        add_step("drone", route_index, f"S{launch_sat}", load=initial_load,
                 battery=instance.battery, action="Launch",
                 load_before_kg=initial_load, load_after_kg=initial_load,
                 departure_time_min=departure, satellite_ready_time_min=satellite_ready,
                 wait=launch_wait, wait_at="satellite" if launch_wait else None)
        now = departure
        legs = detail.get("legs", [])
        for leg in legs:
            from_node, to_node = int(leg["from"]), int(leg["to"])
            from_id = f"S{from_node}" if from_node < s_count else f"C{from_node-s_count}"
            to_id = f"S{to_node}" if to_node < s_count else f"C{to_node-s_count}"
            if to_node >= s_count:
                ci = to_node-s_count
                action = "Pickup" if instance.customer_types[ci].strip().lower() == "pickup" else "Delivery"
            else:
                action = "Recovery"
            arrival = float(leg.get("arrival_time", now+float(leg.get("travel_time", 0.0))))
            wait = float(leg.get("wait", 0.0))
            service = float(instance.service[to_node]) if to_node >= s_count else 0.0
            after = float(leg.get("load_after", leg.get("load_before", 0.0)))
            add_step("drone", route_index, to_id, from_id,
                     float(leg.get("distance", 0.0)), float(leg.get("travel_time", 0.0)),
                     wait, "customer" if wait else None,
                     float(leg.get("load_before", 0.0)),
                     float(leg.get("battery_after", 0.0)), action,
                     load_before_kg=float(leg.get("load_before", 0.0)),
                     load_after_kg=after, energy_wh=float(leg.get("energy", 0.0)),
                     arrival_time_min=arrival,
                     departure_time_min=arrival+wait+service,
                     customer_service_min=service)
            now = arrival+service+wait

    truck_names = [f"D{i}" for i in range(d_count)] + [f"S{i}" for i in range(s_count)]
    drone_names = [f"S{i}" for i in range(s_count)] + [f"C{i}" for i in range(instance.n_customers)]
    distance_summary = {
        "distance_unit": "km", "time_unit": "min",
        "truck_speed_kmh": instance.truck_speed, "drone_speed_kmh": instance.drone_speed,
        "truck_nodes": truck_names, "truck_distance_km": instance.truck_distance.tolist(),
        "truck_time_min": (60.0*instance.truck_distance/instance.truck_speed).tolist(),
        "drone_nodes": drone_names, "drone_distance_km": instance.drone_distance.tolist(),
        "drone_time_min": (60.0*instance.drone_distance/instance.drone_speed).tolist(),
    }
    return {"nodes": nodes,
            "truck_edges": [edge for edge in edges if edge["kind"] == "truck"],
            "drone_edges": [edge for edge in edges if edge["kind"] == "drone"],
            "truck_routes": truck_paths, "drone_routes": drone_paths,
            "drone_paths": drone_paths, "rotation_steps": rotation_steps,
            "distance_summary": distance_summary}

def _notify(on_event, event_type, generation, fe, budget, hv, cv, obj, results,
            archive, epsilon, nr, instance, early_stopped=False, stop_reason=None,
            egecs_evaluated=0, generation_budget=0, es_window=8,
            es_relative_threshold=0.00005, maturity_fraction=0.60,
            sigma=0.0, n_r=None, egecs_local_stopped=False,
            egecs_stop_reason=None, egecs_local_front=None,
            egecs_candidates=0, egecs_granular_candidates=0,
            egecs_chain_candidates=0, objective_upper=None,
            strict_phase_started=False, strict_phase_start_fe=0,
            strict_phase_fe=0):
    if on_event is None: return
    feasible_front = []
    seen_objectives = set()
    for entry in archive:
        objective_key = tuple(round(float(value), 10) for value in entry["obj"])
        if objective_key in seen_objectives:
            continue
        seen_objectives.add(objective_key)
        solution_route = _live_route(entry["result"], instance)
        feasible_front.append({
            "id": entry["id"], "f1": float(entry["obj"][0]),
            "f2": float(entry["obj"][1]), "cv": 0.0,
            "FC": float(entry["obj"][0]), "OC": float(entry["obj"][1]),
            "nodes": solution_route["nodes"],
            "best_route": {"truck_edges": solution_route["truck_edges"],
                           "drone_edges": solution_route["drone_edges"],
                           "truck_routes": solution_route["truck_routes"],
                           "drone_routes": solution_route["drone_routes"],
                           "drone_paths": solution_route["drone_paths"],
                           "rotation_steps": solution_route["rotation_steps"]},
            "rotation_steps": solution_route["rotation_steps"],
            "distance_summary": solution_route["distance_summary"],
        })
    best_entry = None
    if archive:
        best_entry = min(archive, key=lambda e: float(np.sum(e["obj"])))
        best = best_entry["result"]
    elif results:
        best = min(results, key=lambda r: (r["CV"], r["f1"] + r["f2"]))
    else: best = None
    route_data = _live_route(best, instance) if best else {
        "nodes": [], "truck_edges": [], "drone_edges": [],
        "truck_routes": [], "drone_routes": [], "drone_paths": [], "rotation_steps": [],
        "distance_summary": {}}
    payload = {
        "event": event_type, "instance": instance.name,
        "generation": int(generation), "fe_used": int(fe),
        "max_fe": int(budget), "hv": float(hv),
        "cv_zero_count": int(len(archive)),
        "strict_archive_count": int(len(archive)),
        "strict_phase_started": bool(strict_phase_started),
        "strict_phase_start_fe": int(strict_phase_start_fe),
        "strict_phase_fe": int(strict_phase_fe),
        "cv_min": float(np.min(cv)) if len(cv) else None,
        "cv_mean": float(np.mean(cv)) if len(cv) else None,
        "epsilon": float(epsilon), "nr": float(nr),
        "sigma": float(sigma), "n_r": None if n_r is None else int(n_r),
        "hv_normalization_upper": (None if objective_upper is None
                                   else np.asarray(objective_upper, dtype=float).tolist()),
        "hv_reference": [1.0, 1.0],
        "pareto_front": feasible_front, "early_stopped": bool(early_stopped),
        "stop_reason": stop_reason,
        "egecs_evaluated": int(egecs_evaluated),
        "egecs_candidates": int(egecs_candidates),
        "egecs_granular_candidates": int(egecs_granular_candidates),
        "egecs_ejection_chain_candidates": int(egecs_chain_candidates),
        "egecs_local_stopped": bool(egecs_local_stopped),
        "egecs_stop_reason": egecs_stop_reason,
        "egecs_local_front": egecs_local_front or [],
        "generation_budget": int(generation_budget), "es_window": int(es_window),
        "es_relative_threshold": float(es_relative_threshold),
        "maturity_generation": int(np.ceil(generation_budget * maturity_fraction)),
        "best_f1": float(best["f1"]) if best else None,
        "best_f2": float(best["f2"]) if best else None,
        "best_FC": float(best.get("FC", best["f1"])) if best else None,
        "best_OC": float(best.get("OC", best["f2"])) if best else None,
        "FC": float(best.get("FC", best["f1"])) if best else None,
        "OC": float(best.get("OC", best["f2"])) if best else None,
        "best_cv": float(best["CV"]) if best else None,
        "best_solution_id": best_entry["id"] if best_entry else None,
        "nodes": route_data["nodes"],
        "drone_paths": route_data["drone_paths"],
        "best_route": {"truck_edges": route_data["truck_edges"],
                       "drone_edges": route_data["drone_edges"],
                       "truck_routes": route_data["truck_routes"],
                       "drone_routes": route_data["drone_routes"],
                       "drone_paths": route_data["drone_paths"],
                       "rotation_steps": route_data["rotation_steps"]},
        "rotation_steps": route_data["rotation_steps"],
        "distance_summary": route_data["distance_summary"],
        # Keep the former shape as a compatibility alias for existing consumers.
        "route": {"nodes": route_data["nodes"],
                  "edges": route_data["truck_edges"] + route_data["drone_edges"],
                  "truck_routes": route_data["truck_routes"],
                  "drone_routes": route_data["drone_routes"]},
    }
    on_event(payload)


def run_dsde(instance, population_size=24, generations=20, seed=None,
             cr=1.0, f=0.5, reference=None, *, use_egecs=False,
             use_es=False, early_stopping_window=8,
             early_stopping_threshold=0.00005, maturity_fraction=0.60,
             max_fe=None, on_event=None):
    """Run DSDE with optional EGECS and Pareto-based early stopping.

    FE counts each newly evaluated decision vector exactly once. Strict route
    revalidation of existing plans does not consume FE; EGECS candidates share
    the same budget as DE offspring.
    """
    if population_size < 4: raise ValueError("population_size must be at least 4")
    if generations < 1: raise ValueError("generations must be positive")
    budget = int(population_size * (generations + 1) if max_fe is None else max_fe)
    if budget < population_size: raise ValueError("max_fe must cover initial population")
    started = perf_counter()
    rng = np.random.default_rng(seed)
    dim = 10
    strict_start_fe = int(np.ceil(0.8*budget))
    iteration_budget = max(
        int(generations), int(np.ceil(max(0, budget-population_size)/population_size))+1)
    X = rng.random((population_size, dim))
    fe = population_size
    eval_instance = instance_at_fe(instance, 0, budget)
    X, initial_eta, initial_beta, initial_y = _guide_decisions(
        X, np.full(dim, 0.5), 0, budget, rng)
    obj, cv, results = _evaluate(X, eval_instance)
    parts = _constraint_parts(results)
    zmin = np.min(obj, axis=0)
    epsilon0 = float(np.max(parts[:, 1], initial=0.0))
    # Fixed per-instance bounds make normalized HV comparable across seeds
    # and variants. Only an explicit caller override can change the bounds.
    objective_upper = objective_normalization_upper(instance)
    if reference is not None:
        objective_upper = np.maximum(np.asarray(reference, dtype=float), 1e-12)
    history, epsilon_history, nr_history = [], [], []
    fe_history = [fe]
    search_archive = _update_archive(
        [_archive_entry(x, r) for x, r, c in zip(X, results, cv) if c == 0.0],
        population_size)
    strict_initial, initial_strict_entries = _strict_archive_candidates(X, results, instance)
    strict_archive = _update_archive(initial_strict_entries, population_size)
    history.append(normalized_hypervolume_2d(
        np.asarray([e["obj"] for e in strict_archive]).reshape(-1, 2), objective_upper)
        if strict_archive else 0.0)
    strict_initial_obj = np.asarray([[r["f1"], r["f2"]] for r in strict_initial]).reshape(-1, 2)
    strict_initial_cv = np.asarray([r["CV"] for r in strict_initial])
    _notify(on_event, "started", 0, fe, budget, history[-1], strict_initial_cv,
            strict_initial_obj, strict_initial, strict_archive, 0.0, 0,
            instance, generation_budget=iteration_budget,
            es_window=early_stopping_window,
            es_relative_threshold=early_stopping_threshold,
            maturity_fraction=maturity_fraction,
            objective_upper=objective_upper, strict_phase_start_fe=strict_start_fe)
    stopped_early = False
    local_search_stops = 0
    egecs_evaluations_total = 0
    egecs_decoder_calls = 0
    egecs_rejected_proposals = 0
    egecs_inner_simulations = 0
    egecs_local_runtime_sec = 0.0
    completed_generations = 0
    movement_history = []
    convergence_history = []
    sigma = 0.0
    sigma_history = []
    radius_history = []
    previous_mean = 1.0
    roc_current = float("inf")
    previous_X = X.copy()
    sigma_adapted = False
    elite = X[int(np.argmin(np.sum(obj, axis=1)))].copy()
    eta_history, beta_history, window_relaxation_history = [], [], []
    strict_phase_started = False
    strict_phase_fe = 0
    for gen in range(1, iteration_budget + 1):
        remaining = budget - fe
        if remaining <= 0: break

        # Re-score the current physical population with original windows at
        # the exact boundary before strict candidates re-enter selection.
        if fe >= strict_start_fe and not strict_phase_started:
            strict_population = [_strict_route_evaluation(r, instance) for r in results]
            if all(r is not None for r in strict_population):
                results = strict_population
                obj = np.asarray([[r["f1"], r["f2"]] for r in results])
                cv = np.asarray([r["CV"] for r in results])
                parts = _constraint_parts(results)
                zmin = np.min(obj, axis=0)
                epsilon0 = float(np.max(parts[:, 1], initial=0.0))
                strict_phase_started = True
                strict_population_entries = [
                    _archive_entry(x, r) for x, r in zip(X, results)
                    if is_strictly_feasible(r)]
                strict_archive = _update_archive(
                    [*strict_archive, *strict_population_entries], population_size)
                # Never seed strict EGECS search with relaxed objective values.
                search_archive = _update_archive(strict_population_entries, population_size)

        eps = _dcr(parts[:, 1], fe, budget, epsilon0)
        strict_regime = fe >= strict_start_fe
        eval_instance = instance if strict_regime else instance_at_fe(instance, fe, budget)
        progress = gen / max(1, iteration_budget)
        radius = _niche_radius(progress, dim, sigma)
        n_r = max(1, int(round(np.sqrt(dim) * max(0.0, 1.0-progress))))
        candidate_limit = min(population_size, remaining)
        if not strict_regime:
            candidate_limit = min(candidate_limit, strict_start_fe-fe)
        egecs_result = (generate_neighbors(
            search_archive, eval_instance, rng, max_evaluations=candidate_limit//2,
            use_es=use_es, strict_instance=instance) if use_egecs and search_archive else {
                "candidates": [], "evaluations": 0, "stopped_early": False,
                "candidates_generated": 0, "granular_candidates": 0,
                "ejection_chain_candidates": 0,
                "stop_reason": None, "local_front": []})
        egecs_candidates = egecs_result["candidates"]
        egecs_count = int(egecs_result["evaluations"])
        egecs_evaluations_total += egecs_count
        egecs_decoder_calls += int(egecs_result.get("decoder_calls", 0))
        egecs_rejected_proposals += int(egecs_result.get("rejected_proposals", 0))
        egecs_inner_simulations += int(egecs_result.get("inner_simulations", 0))
        egecs_local_runtime_sec += float(egecs_result.get("local_runtime_sec", 0.0))
        offspring_count = candidate_limit - egecs_count
        offspring_X = _offspring(X, obj, cv, eps, gen, generations, rng, cr, f,
                                 constraint_parts=parts, zmin=zmin)[:offspring_count]
        offspring_X, eta, beta, window_relaxation = _guide_decisions(
            offspring_X, elite, fe, budget, rng)
        offspring_obj, offspring_cv, offspring_results = _evaluate(offspring_X, eval_instance) if len(offspring_X) else (
            np.empty((0, 2)), np.empty(0), [])
        egecs_X = [candidate["x"] for candidate in egecs_candidates]
        egecs_results = [candidate["result"] for candidate in egecs_candidates]
        egecs_obj = np.asarray([[r["f1"], r["f2"]] for r in egecs_results], dtype=float).reshape(-1, 2)
        egecs_cv = np.asarray([r["CV"] for r in egecs_results], dtype=float)
        trial_X = [*offspring_X, *egecs_X]
        trial_obj = np.vstack((offspring_obj, egecs_obj))
        trial_cv = np.r_[offspring_cv, egecs_cv]
        trial_results = [*offspring_results, *egecs_results]
        trial_parts = _constraint_parts(trial_results)
        fe += len(trial_X)
        if strict_regime:
            strict_phase_fe += len(trial_X)
        XX = np.vstack((X, trial_X))
        OO = np.vstack((obj, trial_obj))
        CC = np.r_[cv, trial_cv]
        PP = np.vstack((parts, trial_parts))
        all_results = [*results, *trial_results]
        selected = _select(XX, OO, CC, population_size, eps, n_r, radius,
                           constraint_parts=PP)
        X, obj, cv = XX[selected], OO[selected], CC[selected]
        parts = PP[selected]
        results = [all_results[i] for i in selected]
        if len(trial_obj):
            zmin = np.minimum(zmin, np.min(trial_obj, axis=0))
        search_pool = list(search_archive)
        for x, result in zip(trial_X, trial_results):
            if result["CV"] == 0.0:
                search_pool.append(_archive_entry(x, result))
        search_archive = _update_archive(search_pool, population_size)

        if strict_regime:
            strict_results = trial_results
            strict_entries = [_archive_entry(x, r) for x, r in zip(trial_X, strict_results)
                              if is_strictly_feasible(r)]
        else:
            strict_results, strict_entries = _strict_archive_candidates(
                trial_X, trial_results, instance)
        strict_archive = _update_archive(
            [*strict_archive, *strict_entries], population_size)
        hv = normalized_hypervolume_2d(
            np.asarray([e["obj"] for e in strict_archive]).reshape(-1, 2), objective_upper)
        if not strict_archive:
            hv = 0.0
        history.append(hv)
        fe_history.append(fe)
        epsilon_history.append(eps); nr_history.append(n_r)
        radius_history.append(radius)
        mean_obj = float(np.mean(np.sum(obj, axis=1)))
        if gen % 2 == 0:
            roc_current = float(abs(mean_obj-previous_mean) / max(abs(previous_mean), 1e-12))
            convergence_history.append(roc_current)
            previous_mean = mean_obj
        movement_history.append(float(np.mean(np.linalg.norm(X-previous_X, axis=1))))
        fronts = _fronts(obj, np.zeros(len(obj)), np.zeros(len(obj)), 0.0)
        pnd = len(fronts[0])/max(1, len(X)) if fronts else 0.0
        if gen % 2 == 0 and not sigma_adapted:
            if pnd > 0.9 and roc_current < 1e-3:
                sigma = float(np.floor(abs((iteration_budget/2.0)-gen)/3.0))
                sigma_adapted = True
        elite = X[int(np.argmin(np.sum(obj, axis=1)))].copy()
        eta_history.append(float(eta)); beta_history.append(float(beta))
        window_relaxation_history.append(float(window_relaxation))
        previous_X = X.copy()
        sigma_history.append(float(sigma))
        completed_generations = gen
        local_stopped = bool(egecs_result["stopped_early"])
        if local_stopped:
            local_search_stops += 1
        local_stop_reason = egecs_result["stop_reason"]
        notify_results = strict_results if strict_results else results
        notify_obj = np.asarray([[r["f1"], r["f2"]] for r in notify_results]).reshape(-1, 2)
        notify_cv = np.asarray([r["CV"] for r in notify_results])
        if use_egecs:
            _notify(on_event, "egecs", gen, fe, budget, hv, notify_cv, notify_obj,
                    notify_results, strict_archive,
                    eps, radius, instance, egecs_evaluated=egecs_count,
                    generation_budget=iteration_budget, es_window=early_stopping_window,
                    es_relative_threshold=early_stopping_threshold,
                    maturity_fraction=maturity_fraction, sigma=sigma, n_r=n_r,
                    egecs_local_stopped=local_stopped,
                    egecs_stop_reason=local_stop_reason,
                    egecs_local_front=egecs_result["local_front"],
                    egecs_candidates=egecs_result["candidates_generated"],
                    egecs_granular_candidates=egecs_result["granular_candidates"],
                    egecs_chain_candidates=egecs_result["ejection_chain_candidates"],
                    objective_upper=objective_upper,
                    strict_phase_started=strict_phase_started,
                    strict_phase_start_fe=strict_start_fe, strict_phase_fe=strict_phase_fe)
        _notify(on_event, "generation", gen, fe, budget, hv, notify_cv,
                notify_obj, notify_results, strict_archive,
                eps, radius, instance, early_stopped=False,
                stop_reason=None, generation_budget=iteration_budget,
                es_window=early_stopping_window,
                es_relative_threshold=early_stopping_threshold,
                maturity_fraction=maturity_fraction, sigma=sigma, n_r=n_r,
                egecs_local_stopped=local_stopped,
                egecs_stop_reason=local_stop_reason,
                egecs_local_front=egecs_result["local_front"],
                egecs_candidates=egecs_result["candidates_generated"],
                egecs_granular_candidates=egecs_result["granular_candidates"],
                egecs_chain_candidates=egecs_result["ejection_chain_candidates"],
                objective_upper=objective_upper,
                strict_phase_started=strict_phase_started,
                strict_phase_start_fe=strict_start_fe, strict_phase_fe=strict_phase_fe)
    if not strict_phase_started:
        final_population = [_strict_route_evaluation(r, instance) for r in results]
        if all(r is not None for r in final_population):
            results = final_population
            obj = np.asarray([[r["f1"], r["f2"]] for r in results])
            cv = np.asarray([r["CV"] for r in results])
    archive_results = [entry["result"] for entry in strict_archive]
    feasible = archive_results.copy()
    return {"population": results, "feasible": feasible, "archive": archive_results,
            "archive_solutions": strict_archive,
            "strict_archive": archive_results,
            "objectives": obj, "cv": cv, "hv": history[-1], "hv_history": history,
            "epsilon_history": epsilon_history, "n_r_history": nr_history,
            "fe_history": fe_history,
            "reference": np.asarray([1.0, 1.0]),
            "objective_normalization_upper": objective_upper,
            "sigma_history": sigma_history, "niche_radius_history": radius_history,
            "eta_history": eta_history, "beta_history": beta_history,
            "window_relaxation_history": window_relaxation_history,
            "decision_dimension": dim,
            "strict_phase_started": strict_phase_started,
            "strict_phase_start_fe": strict_start_fe,
            "strict_phase_fe": strict_phase_fe,
            "FE": fe, "generations": completed_generations,
            "runtime_seconds": perf_counter() - started, "stopped_early": stopped_early,
            "egecs_local_search_stops": local_search_stops,
            "egecs_evaluations": egecs_evaluations_total,
            "egecs_decoder_calls": egecs_decoder_calls,
            "egecs_rejected_proposals": egecs_rejected_proposals,
            "egecs_inner_simulations": egecs_inner_simulations,
            "egecs_local_runtime_sec": egecs_local_runtime_sec,
            "max_FE": budget}
