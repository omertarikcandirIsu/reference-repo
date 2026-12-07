"""PlatEMO-aligned route decoding and evaluation for 2E-VRPLDTW."""
from __future__ import annotations

from functools import lru_cache
from itertools import product, permutations
import math
from dataclasses import replace
import numpy as np
from .instance import Instance

POWER_C = 9.81**3 / np.sqrt(2 * 1.225 * (np.pi * 10.0**2) * 4)
SATELLITE_LOAD_MIN = 5.0  # PlatEMO time_violate.m: minutes per delivery parcel


def objective_normalization_upper(instance: Instance) -> np.ndarray:
    """Return a deterministic feasible-objective upper bound for one instance.

    The bound is independent of the run, seed, and algorithm variant. At most
    one drone sortie can be assigned per customer; each feasible sortie uses
    no more than the battery capacity. Truck delivery tasks are bounded by
    splitting every delivery customer's demand into truck-capacity chunks.
    Every truck tour edge is bounded by the largest edge in the instance.
    A small margin keeps an attainable boundary point strictly below HV ref 1.
    """
    n_customers = instance.n_customers
    delivery_tasks = sum(
        math.ceil(float(demand) / instance.truck_capacity)
        for demand, kind in zip(instance.demand, instance.customer_types)
        if kind.strip().lower() == "delivery" and demand > 0.0
    )
    max_truck_edge = float(np.max(instance.truck_distance, initial=0.0))
    truck_distance_upper = 2.0 * delivery_tasks * max_truck_edge
    f1_upper = (delivery_tasks * instance.truck_cost
                + n_customers * instance.drone_cost)
    f2_upper = (truck_distance_upper * instance.truck_distance_cost
                + n_customers * instance.battery * instance.drone_energy_cost)
    margin = 1.0 + 1e-9
    return np.maximum(np.asarray([f1_upper, f2_upper]) * margin, 1e-12)


def _is_pickup(instance: Instance, ci: int) -> bool:
    return instance.customer_types[ci].strip().lower() == "pickup"


def dynamic_window_relaxation(fe: int, max_fe: int) -> float:
    """Ca1_23_15_TW sigmoid window expansion, returning its ``y`` factor."""
    # The ceil boundary is shared with DSDE's strict-stage transition, so no
    # candidate evaluated at or beyond the final-20% threshold is relaxed.
    if max_fe <= 0 or fe >= math.ceil(0.8 * max_fe):
        return 0.0
    ratio = 1.0 + math.exp(-15.0 * ((fe / (0.8 * max_fe)) - 0.5))
    return float(0.5 - 0.5 / ratio)


def instance_at_fe(instance: Instance, fe: int, max_fe: int) -> Instance:
    """Build the evaluation view whose windows are relaxed at this FE point."""
    y = dynamic_window_relaxation(fe, max_fe)
    if y == 0.0:
        return instance
    windows = np.asarray(instance.windows, dtype=float).copy()
    windows[:, 0] *= 1.0-y
    windows[:, 1] *= 1.0+y
    return replace(instance, windows=windows)


def aimfcn6_priority_features(instance: Instance) -> np.ndarray:
    """Return aimFcn6's six customer features in its original column order."""
    n = instance.n_customers
    if n == 0:
        return np.empty((0, 6), dtype=float)
    windows = np.asarray(instance.windows, dtype=float)
    starts, ends = windows[:, 0], windows[:, 1]
    centers = (starts+ends)/2.0
    widths = ends-starts
    sat_dist = instance.drone_distance[instance.n_satellites:, :instance.n_satellites]
    nearest = np.argmin(sat_dist, axis=1)
    min_dist = sat_dist[np.arange(n), nearest]
    travel = 60.0*min_dist/instance.drone_speed
    slack = ends-(starts+travel)
    demand = np.asarray(instance.demand, dtype=float)
    load_sensitivity = (5.0+demand)**1.5*min_dist

    def minmax(values):
        values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0,
                               posinf=0.0, neginf=0.0)
        span = float(np.max(values)-np.min(values)) if values.size else 0.0
        return (values-np.min(values))/(span+np.finfo(float).eps)

    max_width = float(np.max(np.nan_to_num(widths, nan=0.0, posinf=0.0)))
    max_demand = float(np.max(demand)) if demand.size else 0.0
    return np.column_stack((
        minmax(centers),
        np.nan_to_num(widths, nan=0.0, posinf=0.0)/(max_width+np.finfo(float).eps),
        minmax(min_dist),
        demand/(max_demand+np.finfo(float).eps),
        minmax(slack),
        minmax(load_sensitivity),
    ))


def _return_satellite(instance: Instance, customer_node: int) -> int:
    return int(np.argmin(instance.drone_distance[customer_node, :instance.n_satellites]))


def _truck_plan(instance: Instance, drone_routes: list[list[int]]) -> dict:
    """Assign satellite delivery tasks to variable truck tours.

    Small benchmark instances use exhaustive depot assignment and route-order
    search with the same lexicographic objective as ``insert_sat.m``: minimize
    the number of 100 kg tours first, then total distance. Larger task sets use
    a capacity-feasible nearest-neighbour fallback.
    """
    s_count, d_count = instance.n_satellites, instance.n_depots
    customers_by_sat = {s: [] for s in range(s_count)}
    for route in drone_routes:
        if len(route) > 1:
            sat, *nodes = route
            if nodes and nodes[-1] < s_count:
                nodes.pop()  # tolerate already-closed physical paths
            customers_by_sat[sat].extend(nodes)
    deliveries = {s: sum(instance.demand[n-s_count] for n in cs
                         if not _is_pickup(instance, n-s_count))
                  for s, cs in customers_by_sat.items()}

    # insert_sat splits the required delivery flow at a satellite into
    # capacity-sized visit tasks. Each task is transported on one truck tour.
    tasks = []
    for sat, total in deliveries.items():
        remaining = float(total)
        while remaining > 1e-9:
            amount = min(instance.truck_capacity, remaining)
            tasks.append({"sat": sat, "delivery_drop": amount})
            remaining -= amount
    if not tasks:
        return {"truck_tours": [], "customers_by_sat": customers_by_sat,
                "delivery_by_sat": deliveries, "sat_arrival": np.zeros(s_count),
                "sat_delivered": {s: 0.0 for s in range(s_count)}}

    loads = np.asarray([t["delivery_drop"] for t in tasks])
    sats = [int(t["sat"]) for t in tasks]
    max_assignments = d_count ** len(tasks)

    def solve_depot(depot: int, indexes: tuple[int, ...]):
        """Exact capacity-constrained route partition for one depot (n <= 10)."""
        n = len(indexes)
        if n == 0:
            return (0, 0.0, [])
        if n > 8:
            remaining = list(indexes)
            batches = []
            while remaining:
                batch, batch_load = [], 0.0
                for idx in list(remaining):
                    if batch_load+loads[idx] <= instance.truck_capacity+1e-9:
                        batch.append(idx); batch_load += loads[idx]; remaining.remove(idx)
                batches.append(batch)
            tours = []
            distance = 0.0
            for batch in batches:
                order = []
                left = set(batch); current = depot
                while left:
                    idx = min(left, key=lambda k: instance.truck_distance[
                        current, d_count+sats[k]])
                    order.append(idx); left.remove(idx); current = d_count+sats[idx]
                distance += _tour_distance(instance, depot, [sats[k] for k in order])
                tours.append(order)
            return len(tours), distance, tours

        local = tuple(indexes)
        @lru_cache(None)
        def best_order(mask: int):
            chosen = [local[i] for i in range(n) if mask & (1 << i)]
            if not chosen:
                return 0.0, ()
            best = (float("inf"), ())
            # For small sets, exact permutation is deterministic and mirrors
            # insert_sat's shortest-distance tie break after tour count.
            for order in permutations(chosen):
                dist = _tour_distance(instance, depot, [sats[k] for k in order])
                if dist < best[0]-1e-12:
                    best = (dist, order)
            return best

        @lru_cache(None)
        def partition(mask: int):
            if mask == 0:
                return (0, 0.0, ())
            first = mask & -mask
            best = (10**9, float("inf"), ())
            subset = mask
            while subset:
                if subset & first:
                    idxs = [local[i] for i in range(n) if subset & (1 << i)]
                    load = float(sum(loads[k] for k in idxs))
                    if load <= instance.truck_capacity+1e-9:
                        distance, order = best_order(subset)
                        rest = partition(mask ^ subset)
                        candidate = (rest[0]+1, rest[1]+distance,
                                     (list(order),)+rest[2])
                        if candidate[:2] < best[:2]:
                            best = candidate
                subset = (subset-1) & mask
            return best
        return partition((1 << n)-1)

    best = None
    assignments = product(range(d_count), repeat=len(tasks)) if max_assignments <= 50000 else None
    if assignments is not None:
        for assignment in assignments:
            tours, distance, grouped = 0, 0.0, []
            valid = True
            for depot in range(d_count):
                indexes = tuple(i for i, d in enumerate(assignment) if d == depot)
                count, dist, depot_tours = solve_depot(depot, indexes)
                if not np.isfinite(dist):
                    valid = False; break
                tours += count; distance += dist
                grouped.extend((depot, route) for route in depot_tours)
            if valid and (best is None or (tours, distance) < best[:2]):
                best = (tours, distance, grouped)
    if best is None:
        # Capacity-feasible fallback assignment for very large task sets.
        grouped = []
        for depot in range(d_count):
            indexes = tuple(i for i, sat in enumerate(sats)
                            if int(np.argmin(instance.truck_distance[:d_count,
                                d_count+sat])) == depot)
            _, _, depot_tours = solve_depot(depot, indexes)
            grouped.extend((depot, route) for route in depot_tours)
        best = (len(grouped), sum(_tour_distance(instance,d,[sats[i] for i in r])
                                  for d,r in grouped), grouped)

    tours_out = []
    sat_arrival = np.zeros(s_count, dtype=float)
    # Truck vehicles are separate trips and depart at time zero, as in mfirst.
    for depot, task_order in best[2]:
        sat_sequence = [sats[i] for i in task_order]
        distance = _tour_distance(instance, depot, sat_sequence)
        current, time = depot, 0.0
        load = float(sum(loads[i] for i in task_order))
        initial_load = load
        max_load = load
        stops = []
        for task_idx in task_order:
            sat = sats[task_idx]
            leg = float(instance.truck_distance[current, d_count+sat])
            time += 60.0*leg/instance.truck_speed
            arrival = time
            dropped = float(loads[task_idx])
            load = max(0.0, load-dropped)
            stops.append({"satellite": sat, "arrival_time": arrival,
                          "delivery_drop": dropped, "load_before": load+dropped,
                          "load_after": load,
                          "remaining_capacity": instance.truck_capacity-load})
            sat_arrival[sat] = max(sat_arrival[sat], arrival)
            time += float(instance.service[sat])  # sigma_s before leaving satellite
            current = d_count+sat
        time += 60.0*float(instance.truck_distance[current, depot])/instance.truck_speed
        tours_out.append({"depot": depot, "satellites": sat_sequence,
                          "task_indexes": list(task_order), "stops": stops,
                          "load": initial_load, "max_load": max_load,
                          "capacity_violation": max(0.0,max_load-instance.truck_capacity),
                          "distance": distance, "start_time": 0.0,
                          "return_time": time})

    return {"truck_tours": tours_out, "customers_by_sat": customers_by_sat,
            "delivery_by_sat": deliveries, "sat_arrival": sat_arrival,
            "sat_delivered": deliveries.copy()}


def _tour_distance(instance: Instance, depot: int, satellites: list[int]) -> float:
    """Closed depot tour distance for an ordered satellite sequence."""
    if not satellites:
        return 0.0
    d_count = instance.n_depots
    nodes = [depot, *[d_count+s for s in satellites], depot]
    return float(sum(instance.truck_distance[a,b] for a,b in zip(nodes,nodes[1:])))

def _simulate(instance: Instance, drone_routes: list[list[int]], *,
              route_closure_violation: float = 0.0) -> dict:
    """Evaluate one decoded route set, including truck/drone synchronization."""
    s_count = instance.n_satellites
    open_routes, recovery_satellites = [], []
    for route in drone_routes:
        route = list(route)
        if len(route) >= 3 and route[-1] < s_count:
            open_routes.append(route[:-1])
            recovery_satellites.append(int(route[-1]))
        else:
            open_routes.append(route)
            recovery_satellites.append(_return_satellite(instance, route[-1]))
    drone_routes = open_routes
    truck = _truck_plan(instance, drone_routes)
    cv_truck = cv_drone_capacity = cv_battery = cv_tw = 0.0
    visits = np.zeros(instance.n_customers, dtype=int)
    for route in drone_routes:
        for node in route:
            customer_index = int(node)-s_count
            if 0 <= customer_index < instance.n_customers:
                visits[customer_index] += 1
    cv_coverage = float(np.sum(np.abs(visits-1)))
    drone_energy = 0.0
    energy_by_route = []
    flight_by_route = []
    departure_times = [0.0] * len(drone_routes)
    route_details = [None] * len(drone_routes)

    for tour in truck["truck_tours"]:
        cv_truck += tour["capacity_violation"]
    # PlatEMO mfirst also counts truck trips beyond its fleet allowance.
    max_trucks = max(1, 3*int(np.ceil(sum(instance.demand)/max(instance.truck_capacity, 1e-12))))
    cv_truck += max(0, len(truck["truck_tours"])-max_trucks)

    # Route loading queue is shared by sorties launched from the same satellite.
    sat_ready = truck["sat_arrival"] + instance.service[:s_count]
    queue_end = sat_ready.copy()
    indexed_routes = []
    for route_index, route in enumerate(drone_routes):
        if len(route) < 2:
            continue
        sat, *customers = route
        first_ci = customers[0]-s_count
        indexed_routes.append((float(instance.windows[first_ci, 0]), route_index, sat, customers))
    by_sat: dict[int, list] = {s: [] for s in range(s_count)}
    for item in indexed_routes:
        by_sat[item[2]].append(item)
    starts = {}
    for sat, sorties in by_sat.items():
        sorties.sort(key=lambda item: (item[0], item[1]))
        for earliest, route_index, _, customers in sorties:
            delivery_count = sum(not _is_pickup(instance, n-s_count) for n in customers)
            if delivery_count:
                load_start = max(sat_ready[sat], queue_end[sat])
                load_end = load_start + instance.satellite_load_time*delivery_count
                queue_end[sat] = load_end
            else:
                load_end = sat_ready[sat]
            starts[route_index] = load_end

    for route_index, route in enumerate(drone_routes):
        if len(route) < 2:
            continue
        sat, *customers = route
        delivery_load = sum(instance.demand[n-s_count] for n in customers
                            if not _is_pickup(instance, n-s_count))
        load = delivery_load
        cv_drone_capacity += max(0.0, load-instance.drone_capacity)
        max_load = load
        now = starts.get(route_index, sat_ready[sat])
        now_energy = float(sat_ready[sat])
        previous = sat
        energy = 0.0
        flight_time = 0.0
        battery = float(instance.battery)
        legs = []
        for pos, node in enumerate(customers):
            ci = node-s_count
            distance = float(instance.drone_distance[previous, node])
            travel = 60.0*distance/instance.drone_speed
            earliest, latest = instance.windows[ci]
            arrival = now+travel
            if pos == 0:
                # msecond: delay launch where possible; no first-leg hover energy.
                depart = max(now, earliest-travel) if np.isfinite(earliest) else now
                departure_times[route_index] = float(depart)
                arrival = depart+travel
                wait = 0.0
                now = depart
                depart_e = max(now_energy, earliest-travel) if np.isfinite(earliest) else now_energy
                arrival_e = depart_e+travel
                wait_e = 0.0
            else:
                wait = max(0.0, earliest-arrival) if np.isfinite(earliest) else 0.0
                arrival_e = now_energy+travel
                wait_e = max(0.0, earliest-arrival_e) if np.isfinite(earliest) else 0.0
            if np.isfinite(latest):
                cv_tw += max(0.0, arrival-latest)
            leg_energy = POWER_C*(5.0+load)**1.5*(distance/instance.drone_speed+wait_e/60.0)
            energy += leg_energy
            battery -= leg_energy
            flight_time += travel+wait
            now = arrival+wait+instance.service[s_count+ci]
            now_energy = arrival_e+wait_e+instance.service[s_count+ci]
            load_before_service = load
            if _is_pickup(instance, ci):
                load += instance.demand[ci]
            else:
                load -= instance.demand[ci]
            if load < -1e-9:
                cv_drone_capacity += -load
                load = 0.0
            max_load = max(max_load, load)
            cv_drone_capacity += max(0.0, load-instance.drone_capacity)
            legs.append({"from": previous, "to": node, "distance": distance,
                         "travel_time": travel, "wait": wait,
                         "load_before": float(load_before_service),
                         "load_after": float(load), "battery_before": float(battery+leg_energy),
                         "energy": float(leg_energy), "battery_after": float(battery),
                         "arrival_time": float(arrival)})
            previous = node

        end_sat = recovery_satellites[route_index]
        back = float(instance.drone_distance[previous, end_sat])
        return_energy = POWER_C*(5.0+load)**1.5*(back/instance.drone_speed)
        energy += return_energy
        battery -= return_energy
        legs.append({"from": previous, "to": end_sat, "distance": back,
                     "travel_time": 60.0*back/instance.drone_speed, "wait": 0.0,
                     "load_before": float(load), "load_after": float(load),
                     "battery_before": float(battery+return_energy),
                     "energy": float(return_energy), "battery_after": float(battery)})
        flight_time += 60.0*back/instance.drone_speed
        route_details[route_index] = {"launch_satellite": int(sat),
                                      "recovery_satellite": int(end_sat),
                                      "departure_time": float(departure_times[route_index]),
                                      "initial_delivery_load": float(delivery_load),
                                      "legs": legs, "energy": float(energy),
                                      "battery_remaining": float(battery)}
        drone_energy += energy
        energy_by_route.append(float(energy))
        flight_by_route.append(float(flight_time))
        cv_battery += max(0.0, energy-instance.battery)
        cv_drone_capacity += max(0.0, max_load-instance.drone_capacity)

    f1 = len(truck["truck_tours"])*instance.truck_cost + len(energy_by_route)*instance.drone_cost
    truck_distance = sum(t["distance"] for t in truck["truck_tours"])
    f2 = (truck_distance*instance.truck_distance_cost
          + drone_energy*instance.drone_energy_cost)
    constraints = {"truck_capacity": float(cv_truck),
                   "drone_capacity": float(cv_drone_capacity),
                   "battery": float(cv_battery), "time_window": float(cv_tw),
                   "customer_coverage": cv_coverage,
                   "route_closure": float(route_closure_violation)}
    return {"f1": float(f1), "f2": float(f2),
            "FC": float(f1), "OC": float(f2),
            "CV": float(sum(constraints.values())), "constraints": constraints,
            "drone_energy": float(drone_energy), "drone_energy_by_route": energy_by_route,
            "drone_time_by_route": flight_by_route, "drone_route_details": route_details,
            "truck_distance": float(truck_distance),
            "routes": {"truck_routes": [list(t["satellites"]) for t in truck["truck_tours"]],
                       "truck_tours": truck["truck_tours"], "drone_routes": drone_routes,
                       "drone_paths": [route+[recovery_satellites[i]] for i,route in enumerate(drone_routes)],
                       "drone_satellites": [r[0] for r in drone_routes],
                       "satellite_arrival": truck["sat_arrival"].tolist(),
                       "satellite_ready": (truck["sat_arrival"]+instance.service[:s_count]).tolist(),
                       "drone_departure_times": departure_times}}


def decode(x, instance: Instance) -> dict:
    """Decode the 10-gene aimFcn6 strategy representation into drone routes.

    Genes 1--6 weight aimFcn6's customer features, 7--8 parameterize its
    sinusoidal tie-break, 9 chooses the local relocate depth, and 10 is the
    reserved (unused in the reference aimFcn6) strategy slot. For compatibility
    with direct callers, an ``n_customers`` vector remains accepted as legacy
    random keys when its length is not ten.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    n = instance.n_customers
    if x.size == 10:
        genes = np.clip(x, 0.0, 1.0)
        weights = np.exp(genes[:6]-np.max(genes[:6]))
        weights /= np.sum(weights)
        features = aimfcn6_priority_features(instance)
        score = features @ weights
        index = np.arange(1, n+1, dtype=float)
        score += 0.1*np.sin(2.0*np.pi*(index/n*genes[6]+genes[7]))
        order = np.argsort(score, kind="stable")
        ls_level = genes[8]
        ls_passes = 3 if ls_level < 1/3 else 5 if ls_level < 2/3 else 10
        decoder_name = "aimFcn6"
    elif x.size == n and n != 10:
        order = np.argsort(np.clip(x, 0.0, 1.0), kind="stable")
        ls_passes = 0
        decoder_name = "legacy_random_keys"
    else:
        raise ValueError(f"DSDE genotype must have 10 genes (received {x.size})")
    routes: list[list[int]] = []
    s_count = instance.n_satellites

    for ci in order:
        node = s_count+int(ci)
        candidates = []
        # Existing-route insertion across all positions mirrors instert_cus.
        for ri, route in enumerate(routes):
            for pos in range(1, len(route)+1):
                candidate_routes = [r.copy() for r in routes]
                candidate_routes[ri].insert(pos, node)
                ev = _simulate(instance, candidate_routes)
                delta_cv = ev["CV"]
                # Feasible insertions beat infeasible ones; within a class,
                # prefer the lower incremental objective and fewer sorties.
                score = (delta_cv, ev["f1"]+ev["f2"], len(candidate_routes), ri, pos)
                candidates.append((score, candidate_routes))
        # Start a new route at every satellite; insertion cost includes sortie cost.
        for sat in range(s_count):
            candidate_routes = [r.copy() for r in routes]+[[sat, node]]
            ev = _simulate(instance, candidate_routes)
            score = (ev["CV"], ev["f1"]+ev["f2"], len(candidate_routes), len(routes), sat)
            candidates.append((score, candidate_routes))
        _, routes = min(candidates, key=lambda item: item[0])

    best_result = _simulate(instance, routes)
    # aimFcn6 performs a bounded first-improvement 1-0 relocate search inside
    # each sortie. Every candidate is re-evaluated through the full two-echelon
    # evaluator, preserving load, return-satellite, truck, and sync constraints.
    for _ in range(ls_passes):
        improved = False
        for route_idx, route in enumerate(routes):
            for old_pos in range(1, len(route)):
                node = route[old_pos]
                for new_pos in range(1, len(route)+1):
                    if new_pos == old_pos:
                        continue
                    trial = [r.copy() for r in routes]
                    moved = trial[route_idx].pop(old_pos)
                    trial[route_idx].insert(new_pos, moved)
                    candidate = _simulate(instance, trial)
                    better = (candidate["CV"] < best_result["CV"]-1e-9 or
                              (abs(candidate["CV"]-best_result["CV"]) <= 1e-9 and
                               candidate["f1"]+candidate["f2"] <
                               best_result["f1"]+best_result["f2"]-1e-9))
                    if better:
                        routes, best_result = trial, candidate
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    decoded = best_result["routes"]
    decoded.update(decoder=decoder_name, decision_dimension=int(x.size),
                   customer_order=[int(ci) for ci in order],
                   local_search_passes=ls_passes)
    return decoded


def evaluate_routes(drone_paths: list[list[int]], instance: Instance) -> dict:
    """Evaluate a known physical plan with explicit launch and recovery satellites.

    Each path is ``[launch_satellite, customer_node, ..., recovery_satellite]``.
    The returned compatibility field ``drone_routes`` omits the terminal
    recovery marker; ``drone_paths`` retains it explicitly.
    """
    physical_routes = []
    closure_violation = 0.0
    for path in drone_paths:
        route = list(map(int, path))
        if len(route) < 2 or not 0 <= route[0] < instance.n_satellites:
            raise ValueError("drone paths must start at a valid launch satellite")
        closed = 0 <= route[-1] < instance.n_satellites
        if closed:
            if len(route) < 3:
                raise ValueError("a closed drone path must visit at least one customer")
            customer_nodes = route[1:-1]
            if route[-1] >= instance.n_satellites:
                raise ValueError("recovery node must be a satellite")
        else:
            # Keep a customer-terminated path simulatable so closure becomes a
            # positive CV component instead of silently inferring a valid end.
            closure_violation += 1.0
            customer_nodes = route[1:]
        if any(node < instance.n_satellites
               or node >= instance.n_satellites+instance.n_customers
               for node in customer_nodes):
            raise ValueError("drone paths may visit only customer nodes between satellites")
        physical_routes.append(route)
    result = _simulate(instance, physical_routes,
                       route_closure_violation=closure_violation)
    return result


def is_strictly_feasible(result: dict) -> bool:
    """Whether a strict evaluation meets every hard and soft constraint."""
    if float(result.get("CV", np.inf)) != 0.0:
        return False
    constraints = result.get("constraints", {})
    mandatory = ("truck_capacity", "drone_capacity", "battery",
                 "customer_coverage", "route_closure")
    return all(float(constraints.get(name, 0.0)) <= 0.0 for name in mandatory) \
        and float(constraints.get("time_window", 0.0)) <= 0.0


def evaluate(x, instance: Instance) -> dict:
    """Return objectives, aggregate constraint violation and route diagnostics."""
    routes = decode(x, instance)
    result = _simulate(instance, routes["drone_routes"])
    result["routes"] = routes
    result["decision_dimension"] = routes["decision_dimension"]
    result["decoder"] = routes["decoder"]
    return result
