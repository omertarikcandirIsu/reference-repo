"""Dynamic niche, constraint-domination differential evolution (DSDE).

The loop follows Algorithm 1's evaluate -> DCR -> DSDN-CDP environmental
selection cycle. All objectives and CV values come from ``problem.evaluate``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from time import perf_counter
import numpy as np

from metrics import hypervolume_2d
from problem.evaluation import POWER_C, evaluate
from .early_stopping import ParetoEarlyStopping
from .egecs import generate_neighbors


@dataclass
class DSDE:
    population_size: int = 24
    generations: int = 20
    seed: int | None = None
    cr: float = 0.9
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


def _dcr(cv, generation, generations, epsilon0):
    """Dynamic constraint relaxation used by DCR (quadratic decay to zero)."""
    tc = max(1, int(np.ceil(0.8 * generations)))
    if generation >= tc: return 0.0
    return float(epsilon0 * (1.0 - generation / tc) ** 2)


def _dominates(i, j, obj, cv, eps):
    """DSDN-CDP: epsilon-feasibility first, then Pareto dominance."""
    fi, fj = cv[i] <= eps, cv[j] <= eps
    if fi and not fj: return True
    if fj and not fi: return False
    if not fi and not fj:
        return cv[i] < cv[j]
    return bool(np.all(obj[i] <= obj[j]) and np.any(obj[i] < obj[j]))


def _fronts(obj, cv, eps):
    n = len(cv)
    dominates = [[] for _ in range(n)]
    count = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if _dominates(i, j, obj, cv, eps): dominates[i].append(j); count[j] += 1
            elif _dominates(j, i, obj, cv, eps): dominates[j].append(i); count[i] += 1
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


def _select(X, obj, cv, n, eps, n_r):
    """Nondominated selection with decision-space nearest-neighbor niching."""
    chosen = []
    for front in _fronts(obj, cv, eps):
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


def _offspring(X, obj, cv, eps, gen, generations, rng, cr, scale):
    """Elite-guided hybrid DE mutations (rand/1 and current-to-elite/1).

    Eq. (52) supplies the rand/1 difference vector; Eq. (53) guides part of
    the population toward the current epsilon-feasible elite; Eq. (54) applies
    binomial crossover and bounded reflection.
    """
    n, dim = X.shape
    feasible = np.flatnonzero(cv <= eps)
    pool = feasible if len(feasible) else np.arange(n)
    elite = pool[np.argmin(np.sum(obj[pool], axis=1))]
    trial = np.empty_like(X)
    guided_rate = gen / max(1, generations)
    for i in range(n):
        ids = rng.choice(np.delete(np.arange(n), i), size=3, replace=n-1 < 3)
        r1, r2, r3 = X[ids]
        if rng.random() < guided_rate:
            mutant = X[i] + scale * (X[elite] - X[i]) + scale * (r1-r2)
        else:
            mutant = r1 + scale * (r2-r3)
        mask = rng.random(dim) < cr
        mask[rng.integers(dim)] = True
        trial[i] = np.where(mask, mutant, X[i])
    # Reflection preserves variation at the [0,1] random-key bounds.
    trial = np.mod(trial, 2.0)
    return np.where(trial <= 1.0, trial, 2.0-trial)


def _live_route(result, instance):
    """Convert an evaluated solution's routes into labeled map coordinates."""
    routes = result["routes"]
    nodes = []
    def add_node(node_id, kind, label, xy):
        nodes.append({"id": node_id, "type": kind, "kind": kind, "label": label,
                      "x": float(xy[1]), "y": float(xy[0])})

    for i, xy in enumerate(instance.depot_xy): add_node(f"D{i}", "depot", f"Depot {i+1}", xy)
    for i, xy in enumerate(instance.satellite_xy): add_node(f"S{i}", "satellite", f"Satellite {i+1}", xy)
    for i, xy in enumerate(instance.customer_xy): add_node(f"C{i}", "customer", f"Customer {i+1}", xy)

    edges, truck_paths, drone_paths, rotation_steps = [], [], [], []
    step_no = 0
    node_labels = {node["id"]: node["label"] for node in nodes}
    drone_customers_by_sat = {s: [] for s in range(instance.n_satellites)}
    for drone_route in routes["drone_routes"]:
        sat, *customer_nodes = drone_route
        drone_customers_by_sat[sat].extend(customer_nodes)

    def add_step(vehicle, route_index, node_id, from_id=None, distance=0.0,
                 travel=0.0, wait=0.0, wait_at=None, load=0.0, battery=None,
                 action=None):
        nonlocal step_no
        step_no += 1
        rotation_steps.append({
            "step": step_no, "vehicle": vehicle, "route_index": route_index,
            "node_id": node_id, "node_name": node_labels[node_id],
            "from_node_id": from_id, "distance_km": float(distance),
            "travel_time_min": float(travel), "wait_min": float(wait),
            "wait_at": wait_at, "load_kg": float(load),
            "battery_remaining": None if battery is None else float(max(0.0, battery)),
            "action": action,
        })

    for depot, sats in enumerate(routes["truck_routes"]):
        if not sats: continue
        path = [f"D{depot}", *[f"S{s}" for s in sats], f"D{depot}"]
        truck_paths.append(path)
        for a, b in zip(path, path[1:]):
            edges.append({"from": a, "to": b, "kind": "truck",
                          "route_index": len(truck_paths)})
        truck_load = sum(instance.demand[n-instance.n_satellites]
                         for sat in sats for n in drone_customers_by_sat[sat]
                         if instance.customer_types[n-instance.n_satellites].strip().lower() != "pickup")
        add_step("truck", len(truck_paths), path[0], load=truck_load)
        current_load, current = truck_load, path[0]
        for target in path[1:]:
            a_idx = int(current[1:]) if current.startswith("D") else instance.n_depots + int(current[1:])
            b_idx = int(target[1:]) if target.startswith("D") else instance.n_depots + int(target[1:])
            distance = instance.truck_distance[a_idx, b_idx]
            travel = 60.0 * distance / instance.truck_speed
            delivered = 0.0
            collected = 0.0
            if target.startswith("S"):
                sat = int(target[1:])
                for n in drone_customers_by_sat[sat]:
                    ci = n-instance.n_satellites
                    if instance.customer_types[ci].strip().lower() == "pickup":
                        collected += instance.demand[ci]
                    else:
                        delivered += instance.demand[ci]
            add_step("truck", len(truck_paths), target, current, distance, travel,
                     load=current_load)
            current_load = max(0.0, current_load-delivered)+collected
            current = target
    for route in routes["drone_routes"]:
        sat, *customers = route
        if not customers: continue
        final_node = customers[-1]
        end_sat = int(np.argmin(instance.drone_distance[final_node, :instance.n_satellites]))
        path = [f"S{sat}", *[f"C{n-instance.n_satellites}" for n in customers], f"S{end_sat}"]
        drone_paths.append(path)
        route_index = len(drone_paths)
        for a, b in zip(path, path[1:]):
            edges.append({"from": a, "to": b, "kind": "drone",
                          "route_index": route_index})
        initial_load = sum(instance.demand[n-instance.n_satellites] for n in customers
                           if instance.customer_types[n-instance.n_satellites].strip().lower() != "pickup")
        add_step("drone", route_index, path[0], load=initial_load,
                 battery=instance.battery)
        current_id, current_idx, current_time = path[0], sat, 0.0
        load, battery = initial_load, instance.battery
        for node in customers:
            ci = node-instance.n_satellites
            target_id = f"C{ci}"
            target_idx = instance.n_satellites + ci
            distance = instance.drone_distance[current_idx, target_idx]
            travel = 60.0 * distance / instance.drone_speed
            earliest, latest = instance.windows[ci]
            launch_wait = max(0.0, earliest-current_time-travel) if current_id.startswith("S") and np.isfinite(earliest) else 0.0
            current_time += launch_wait
            arrival = current_time+travel
            customer_wait = max(0.0, earliest-arrival) if np.isfinite(earliest) else 0.0
            wait = launch_wait+customer_wait
            energy = POWER_C * (5.0+load)**1.5 * (distance/instance.drone_speed+customer_wait/60.0)
            battery -= energy
            current_time = arrival+customer_wait+instance.service[instance.n_satellites+ci]
            action = instance.customer_types[ci].strip().lower()
            action = "Pickup" if action == "pickup" else "Delivery"
            add_step("drone", route_index, target_id, current_id, distance, travel,
                     wait, "satellite" if launch_wait > 0 else ("customer" if customer_wait > 0 else None),
                     load, battery, action)
            if action == "Pickup": load += instance.demand[ci]
            else: load = max(0.0, load-instance.demand[ci])
            current_id, current_idx = target_id, target_idx
        return_distance = instance.drone_distance[current_idx, end_sat]
        return_time = 60.0*return_distance/instance.drone_speed
        battery -= POWER_C*(5.0+load)**1.5*(return_distance/instance.drone_speed)
        add_step("drone", route_index, f"S{end_sat}", current_id,
                 return_distance, return_time, load=load, battery=battery)

    truck_names = [f"D{i}" for i in range(instance.n_depots)] + [
        f"S{i}" for i in range(instance.n_satellites)]
    drone_names = [f"S{i}" for i in range(instance.n_satellites)] + [
        f"C{i}" for i in range(instance.n_customers)]
    distance_summary = {
        "distance_unit": "km", "time_unit": "min",
        "truck_speed_kmh": instance.truck_speed,
        "drone_speed_kmh": instance.drone_speed,
        "truck_nodes": truck_names, "truck_distance_km": instance.truck_distance.tolist(),
        "truck_time_min": (60.0*instance.truck_distance/instance.truck_speed).tolist(),
        "drone_nodes": drone_names, "drone_distance_km": instance.drone_distance.tolist(),
        "drone_time_min": (60.0*instance.drone_distance/instance.drone_speed).tolist(),
    }
    return {"nodes": nodes,
            "truck_edges": [edge for edge in edges if edge["kind"] == "truck"],
            "drone_edges": [edge for edge in edges if edge["kind"] == "drone"],
            "truck_routes": truck_paths, "drone_routes": drone_paths,
            "rotation_steps": rotation_steps, "distance_summary": distance_summary}


def _notify(on_event, event_type, generation, fe, budget, hv, cv, obj, results,
            archive, epsilon, nr, instance, early_stopped=False, stop_reason=None,
            egecs_evaluated=0, generation_budget=0, es_window=8,
            es_relative_threshold=0.00005, maturity_fraction=0.60):
    if on_event is None: return
    feasible_front = []
    for entry in archive:
        solution_route = _live_route(entry["result"], instance)
        feasible_front.append({
            "id": entry["id"], "f1": float(entry["obj"][0]),
            "f2": float(entry["obj"][1]), "cv": 0.0,
            "nodes": solution_route["nodes"],
            "best_route": {"truck_edges": solution_route["truck_edges"],
                           "drone_edges": solution_route["drone_edges"],
                           "truck_routes": solution_route["truck_routes"],
                           "drone_routes": solution_route["drone_routes"],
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
        "truck_routes": [], "drone_routes": [], "rotation_steps": [],
        "distance_summary": {}}
    payload = {
        "event": event_type, "instance": instance.name,
        "generation": int(generation), "fe_used": int(fe),
        "max_fe": int(budget), "hv": float(hv),
        "cv_zero_count": int(np.sum(np.asarray(cv) == 0.0)),
        "cv_min": float(np.min(cv)) if len(cv) else None,
        "cv_mean": float(np.mean(cv)) if len(cv) else None,
        "epsilon": float(epsilon), "nr": int(nr),
        "pareto_front": feasible_front, "early_stopped": bool(early_stopped),
        "stop_reason": stop_reason,
        "egecs_evaluated": int(egecs_evaluated),
        "generation_budget": int(generation_budget), "es_window": int(es_window),
        "es_relative_threshold": float(es_relative_threshold),
        "maturity_generation": int(np.ceil(generation_budget * maturity_fraction)),
        "best_f1": float(best["f1"]) if best else None,
        "best_f2": float(best["f2"]) if best else None,
        "best_cv": float(best["CV"]) if best else None,
        "best_solution_id": best_entry["id"] if best_entry else None,
        "nodes": route_data["nodes"],
        "best_route": {"truck_edges": route_data["truck_edges"],
                       "drone_edges": route_data["drone_edges"],
                       "truck_routes": route_data["truck_routes"],
                       "drone_routes": route_data["drone_routes"],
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
             cr=0.9, f=0.5, reference=None, *, use_egecs=False,
             use_es=False, early_stopping_window=8,
             early_stopping_threshold=0.00005, maturity_fraction=0.60,
             max_fe=None, on_event=None):
    """Run DSDE with optional EGECS and Pareto-based early stopping.

    FE counts each call to ``problem.evaluate`` exactly once. By default the
    total budget is ``population_size * (generations + 1)`` including initial
    population evaluation; EGECS evaluations share the per-generation budget.
    """
    if population_size < 4: raise ValueError("population_size must be at least 4")
    if generations < 1: raise ValueError("generations must be positive")
    budget = int(population_size * (generations + 1) if max_fe is None else max_fe)
    if budget < population_size: raise ValueError("max_fe must cover initial population")
    started = perf_counter()
    rng = np.random.default_rng(seed)
    dim = instance.n_customers
    X = rng.random((population_size, dim))
    obj, cv, results = _evaluate(X, instance)
    fe = population_size
    epsilon0 = float(np.max(cv, initial=0.0))
    if reference is None:
        ref = np.maximum(np.max(obj, axis=0) * 1.1, np.max(obj, axis=0) + 1e-9)
    else: ref = np.asarray(reference, dtype=float)
    history, epsilon_history, nr_history = [], [], []
    fe_history = [fe]
    archive = [{"id": hashlib.sha1(np.asarray(x, dtype=np.float64).tobytes()).hexdigest()[:12],
                "x": x.copy(), "obj": o.copy(), "result": r}
               for x, o, c, r in zip(X, obj, cv, results) if c == 0.0]
    if archive:
        ao = np.asarray([e["obj"] for e in archive])
        keep = [i for i, p in enumerate(ao) if not np.any(
            np.all(ao <= p, axis=1) & np.any(ao < p, axis=1))]
        archive = [archive[i] for i in keep]
    history.append(hypervolume_2d(np.asarray([e["obj"] for e in archive]).reshape(-1, 2), ref)
                   if archive else 0.0)
    _notify(on_event, "started", 0, fe, budget, history[-1], cv, obj, results,
            archive, 0.0, 0, instance, generation_budget=generations,
            es_window=early_stopping_window,
            es_relative_threshold=early_stopping_threshold,
            maturity_fraction=maturity_fraction)
    stopper = ParetoEarlyStopping(early_stopping_window,
                                  early_stopping_threshold, maturity_fraction)
    stopped_early = False
    completed_generations = 0
    for gen in range(1, generations + 1):
        remaining = budget - fe
        if remaining <= 0: break
        eps = _dcr(cv, gen, generations, epsilon0)
        n_r = max(1, int(round(np.sqrt(dim) * (1.0-gen/generations))))
        candidate_limit = min(population_size, remaining)
        egecs_X = generate_neighbors(archive, instance, rng) if use_egecs and archive else []
        egecs_count = min(len(egecs_X), candidate_limit // 2)
        offspring_count = candidate_limit - egecs_count
        offspring_X = _offspring(X, obj, cv, eps, gen, generations, rng, cr, f)[:offspring_count]
        trial_X = [*offspring_X, *egecs_X[:egecs_count]]
        trial_obj, trial_cv, trial_results = _evaluate(trial_X, instance) if trial_X else (
            np.empty((0, 2)), np.empty(0), [])
        fe += len(trial_X)
        XX = np.vstack((X, trial_X))
        OO = np.vstack((obj, trial_obj))
        CC = np.r_[cv, trial_cv]
        all_results = [*results, *trial_results]
        selected = _select(XX, OO, CC, population_size, eps, n_r)
        X, obj, cv = XX[selected], OO[selected], CC[selected]
        results = [all_results[i] for i in selected]
        # Archive all feasible evaluated candidates, then retain the unique
        # objective nondominated front and one representative per genotype.
        for i, x in enumerate(XX):
            if CC[i] == 0.0 and not any(np.array_equal(x, e["x"]) for e in archive):
                archive.append({
                    "id": hashlib.sha1(np.asarray(x, dtype=np.float64).tobytes()).hexdigest()[:12],
                    "x": x.copy(), "obj": OO[i].copy(), "result": all_results[i]})
        if archive:
            ao = np.asarray([e["obj"] for e in archive])
            keep = [i for i, p in enumerate(ao) if not np.any(
                np.all(ao <= p, axis=1) & np.any(ao < p, axis=1))]
            archive = [archive[i] for i in keep]
        hv = hypervolume_2d(np.asarray([e["obj"] for e in archive]).reshape(-1, 2), ref) if archive else 0.0
        history.append(hv)
        fe_history.append(fe)
        epsilon_history.append(eps); nr_history.append(n_r)
        completed_generations = gen
        should_stop = use_es and stopper.should_stop(history, bool(archive), generations, gen)
        stop_reason = ("feasible Pareto archive matured and HV gain stayed below threshold "
                       f"for {early_stopping_window} generations") if should_stop else None
        if use_egecs:
            _notify(on_event, "egecs", gen, fe, budget, hv, cv, obj, results, archive,
                    eps, n_r, instance, egecs_evaluated=egecs_count,
                    generation_budget=generations, es_window=early_stopping_window,
                    es_relative_threshold=early_stopping_threshold,
                    maturity_fraction=maturity_fraction)
        _notify(on_event, "generation", gen, fe, budget, hv, cv, obj, results,
                archive, eps, n_r, instance, early_stopped=bool(should_stop),
                stop_reason=stop_reason, generation_budget=generations,
                es_window=early_stopping_window,
                es_relative_threshold=early_stopping_threshold,
                maturity_fraction=maturity_fraction)
        if should_stop:
            stopped_early = True
            _notify(on_event, "early_stopping", gen, fe, budget, hv, cv, obj, results,
                    archive, eps, n_r, instance, early_stopped=True,
                    stop_reason=stop_reason, generation_budget=generations,
                    es_window=early_stopping_window,
                    es_relative_threshold=early_stopping_threshold,
                    maturity_fraction=maturity_fraction)
            break
    archive_results = [entry["result"] for entry in archive]
    feasible = [r for r in results if r["CV"] == 0.0]
    if not feasible: feasible = archive_results.copy()
    return {"population": results, "feasible": feasible, "archive": archive_results,
            "objectives": obj, "cv": cv, "hv": history[-1], "hv_history": history,
            "epsilon_history": epsilon_history, "n_r_history": nr_history,
            "fe_history": fe_history,
            "reference": np.asarray(ref), "FE": fe, "generations": completed_generations,
            "runtime_seconds": perf_counter() - started, "stopped_early": stopped_early,
            "max_FE": budget}
