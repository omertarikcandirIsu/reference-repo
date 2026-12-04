"""Genotype decoding and objective/constraint evaluation."""

from __future__ import annotations

import numpy as np

from .instance import Instance

POWER_C = 9.81**3 / np.sqrt(2 * 1.225 * (np.pi * 10.0**2) * 4)


def decode(x, instance: Instance) -> dict:
    """Decode customer priority keys into truck and payload-sensitive drone tours.

    x contains one random-key priority per customer. Customers are assigned in
    increasing key order. Each customer receives a conservative single-stop
    drone sortie; its key selects among feasible satellite options. Truck tours
    visit the satellites that launch those sorties and return to a depot.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size != instance.n_customers:
        raise ValueError(f"x must have {instance.n_customers} customer keys")
    order = np.argsort(x, kind="stable")
    drone_routes: list[list[int]] = []  # node ids: satellite 0..S-1, customer S..
    route_sat: list[int] = []
    for ci in order:
        distances = instance.drone_distance[:instance.n_satellites,
                                            instance.n_satellites + ci]
        choices = np.argsort(distances, kind="stable")
        feasible = []
        for s0 in choices:
            s = int(s0)
            flight = distances[s] / instance.drone_speed
            energy = 2 * POWER_C * (5.0 + instance.demand[ci])**1.5 * flight
            window_width = instance.windows[ci, 1] - instance.windows[ci, 0]
            if (instance.demand[ci] <= instance.drone_capacity
                    and energy <= instance.battery
                    and flight * 60 <= window_width):
                feasible.append(s)
        if not feasible:
            # Keep the customer represented; capacity violation is reported by evaluate.
            s = int(choices[0])
            drone_routes.append([s, instance.n_satellites + int(ci)])
            route_sat.append(s)
            continue
        # A separate sortie per customer is a conservative feasible baseline;
        # the priority genotype still determines launch sequence / truck visits.
        # The customer's random key selects among feasible satellite options;
        # this gives the optimizer an objective-relevant assignment decision.
        s = feasible[min(int(np.clip(x[ci], 0.0, 1.0-1e-15) * len(feasible)),
                         len(feasible)-1)]
        drone_routes.append([s, instance.n_satellites + int(ci)])
        route_sat.append(s)

    # One deterministic truck route per depot, assigning used satellites to nearest depot.
    used = sorted(set(route_sat))
    truck_routes = [[] for _ in range(instance.n_depots)]
    for s in used:
        d = int(np.argmin(instance.truck_distance[:instance.n_depots,
                                                 instance.n_depots + s]))
        truck_routes[d].append(s)
    for route in truck_routes:
        route.sort(key=lambda s: instance.truck_distance[
            instance.n_depots + s, instance.n_depots + s])
    return {"truck_routes": truck_routes, "drone_routes": drone_routes,
            "drone_satellites": route_sat}


def evaluate(x, instance: Instance) -> dict:
    """Return f1, f2, constraint violation CV, decoded routes and diagnostics."""
    routes = decode(x, instance)
    f1 = f2 = cv_capacity = cv_battery = cv_tw = 0.0
    # First echelon truck tours (each tour is depot -> satellites -> depot).
    truck_count = 0
    for depot, sats in enumerate(routes["truck_routes"]):
        if not sats: continue
        truck_count += 1
        load = sum(sum(instance.demand[n-instance.n_satellites]
                       for n in route[1:] if n >= instance.n_satellites)
                   for route, s in zip(routes["drone_routes"], routes["drone_satellites"])
                   if s in sats)
        cv_capacity += max(0.0, load-instance.truck_capacity)
        ids = [depot] + [instance.n_depots+s for s in sats] + [depot]
        f2 += sum(instance.truck_distance[a,b] for a,b in zip(ids, ids[1:])) * 0.1286
    f1 += truck_count * instance.truck_cost

    # Second echelon: load decreases after each delivery; return to nearest satellite.
    energy = 0.0
    for route in routes["drone_routes"]:
        s, *customers = route
        route_energy = 0.0
        customer_indexes = [n-instance.n_satellites for n in customers]
        payload = sum(instance.demand[ci] for ci in customer_indexes
                      if instance.customer_types[ci].strip().lower() != "pickup")
        max_payload = payload
        f1 += instance.drone_cost
        node = s
        t = 0.0
        remaining = payload
        for n in customers:
            ci = n-instance.n_satellites
            dist = instance.drone_distance[node, n]
            travel = 60.0 * dist / instance.drone_speed
            earliest, latest = instance.windows[ci]
            # As in msecond.m, delay the first takeoff to avoid unnecessary
            # hovering before the customer's opening time.
            if n == customers[0] and np.isfinite(earliest):
                t = max(t, earliest - travel)
            t += travel
            if np.isfinite(latest): cv_tw += max(0.0, t-latest)
            wait = max(0.0, earliest-t) if np.isfinite(earliest) else 0.0
            # Eq. (37): P = Cc (5 + instantaneous payload)^(3/2).
            segment_energy = POWER_C * (5.0+remaining)**1.5 * (dist/instance.drone_speed + wait/60.0)
            energy += segment_energy
            route_energy += segment_energy
            t += wait + instance.service[instance.n_satellites+ci]
            if instance.customer_types[ci].strip().lower() == "pickup":
                remaining += instance.demand[ci]
            else:
                remaining = max(0.0, remaining-instance.demand[ci])
            max_payload = max(max_payload, remaining)
            node = n
        end_sat = int(np.argmin(instance.drone_distance[node, :instance.n_satellites]))
        back = instance.drone_distance[node, end_sat]
        return_energy = POWER_C * (5.0+remaining)**1.5 * (back/instance.drone_speed)
        energy += return_energy
        route_energy += return_energy
        cv_capacity += max(0.0, max_payload-instance.drone_capacity)
        if route_energy > instance.battery:
            cv_battery += route_energy-instance.battery
    f2 += energy * 0.001
    cv = cv_capacity + cv_battery + cv_tw
    return {"f1": float(f1), "f2": float(f2), "CV": float(cv),
            "constraints": {"capacity": float(cv_capacity), "battery": float(cv_battery),
                            "time_window": float(cv_tw)},
            "routes": routes, "drone_energy": float(energy)}
