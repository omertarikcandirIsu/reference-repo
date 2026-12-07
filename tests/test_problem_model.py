"""Equation-level checks using small, known truck/drone route plans."""
from dataclasses import replace

import numpy as np

from problem import Instance, decode, evaluate, evaluate_routes, is_strictly_feasible
from problem.evaluation import POWER_C


def _known_instance():
    # Node order in matrices: depot, satellites; satellites, customers.
    truck_distance = np.array([[0., 2., 5.], [2., 0., 2.], [5., 2., 0.]])
    drone_distance = np.array([
        [0., 3., 1., 4., 3.],
        [3., 0., 4., 2., 4.],
        [1., 4., 0., 1., 2.],
        [4., 2., 1., 0., 1.],
        [3., 4., 2., 1., 0.],
    ])
    return Instance(
        name="known-plan", depot_xy=np.array([[0., 0.]]),
        satellite_xy=np.array([[0., 2.], [0., 5.]]),
        customer_xy=np.array([[1., 2.], [2., 2.], [3., 2.]]),
        demand=np.array([2., .5, 1.]),
        windows=np.array([[30., 100.], [40., 100.], [0., 100.]]),
        service=np.array([7., 4., 2., 1., 3.]),
        node_types=("depot", "sat", "sat", "cust", "cust", "cust"),
        customer_types=("delivery", "pickup", "delivery"),
        truck_distance=truck_distance, drone_distance=drone_distance,
    )


def test_known_multistop_route_checks_sync_sigma_and_delivery_pickup_loads():
    instance = _known_instance()
    result = evaluate_routes([[0, 2, 3, 4, 0]], instance)
    route = result["drone_route_details"][0]

    # Truck reaches S0 after 4 min; satellite handling sigma=7 min. The
    # drone's first 6-min leg must arrive at earliest=30, so it launches at 24.
    assert result["routes"]["satellite_arrival"][0] == 4.0
    assert result["routes"]["satellite_ready"][0] == 11.0
    assert route["departure_time"] == 24.0
    assert result["routes"]["drone_paths"] == [[0, 2, 3, 4, 0]]

    legs = route["legs"]
    assert [leg["load_before"] for leg in legs] == [3.0, 1.0, 1.5, .5]
    assert legs[1]["wait"] == 2.0  # customer TW wait consumes energy
    assert result["CV"] == 0.0
    assert result["constraints"]["customer_coverage"] == 0.0
    assert result["constraints"]["route_closure"] == 0.0
    assert route["energy"] < instance.battery
    assert route["battery_remaining"] > 0.0

    # Only delivery demand is put on the truck; pickup demand is not a
    # first-echelon outbound parcel. Its remaining capacity is tracked at S0.
    stop = result["routes"]["truck_tours"][0]["stops"][0]
    assert stop["delivery_drop"] == 3.0
    assert stop["load_before"] == 3.0
    assert stop["load_after"] == 0.0
    assert stop["remaining_capacity"] == 100.0


def test_decode_emits_explicit_nearest_recovery_satellite_and_multistop_path():
    instance = _known_instance()
    result = evaluate(np.array([0.1, 0.2, 0.3]), instance)
    paths = result["routes"]["drone_paths"]
    assert paths
    assert any(len(path) > 3 for path in paths)
    for path in paths:
        assert path[-1] == int(np.argmin(
            instance.drone_distance[path[-2], :instance.n_satellites]))


def test_truck_capacity_opens_another_trip_and_optimizes_satellite_assignment():
    # Two depots are individually nearest to different satellites, but one
    # combined depot tour costs fewer trucks and less overall objective F2.
    td = np.array([[0., 10., 4., 6.], [10., 0., 6., 4.],
                   [4., 6., 0., 2.], [6., 4., 2., 0.]])
    dd = np.ones((4, 4), dtype=float)*.01
    np.fill_diagonal(dd, 0.)
    instance = Instance(
        name="truck-assignment", depot_xy=np.array([[0., 0.], [10., 0.]]),
        satellite_xy=np.array([[4., 0.], [6., 0.]]),
        customer_xy=np.array([[4., 1.], [6., 1.]]),
        demand=np.array([1., 1.]), windows=np.array([[0., 100.], [0., 100.]]),
        service=np.zeros(4), node_types=("depot", "depot", "sat", "sat", "cust", "cust"),
        customer_types=("delivery", "delivery"), truck_distance=td,
        drone_distance=dd,
    )
    one_trip = evaluate_routes([[0, 2, 0], [1, 3, 1]], instance)
    assert len(one_trip["routes"]["truck_tours"]) == 1
    assert len(one_trip["routes"]["truck_tours"][0]["satellites"]) == 2
    assert one_trip["truck_distance"] > 0.0

    # Eleven 10-unit deliveries at one satellite require two 100-unit tours.
    n = 11
    td2 = np.array([[0., 2.], [2., 0.]])
    dd2 = np.full((n+1, n+1), .01)
    np.fill_diagonal(dd2, 0.)
    larger = Instance(
        name="truck-capacity", depot_xy=np.array([[0., 0.]]),
        satellite_xy=np.array([[1., 0.]]),
        customer_xy=np.column_stack((np.arange(n, dtype=float), np.ones(n))),
        demand=np.full(n, 10.), windows=np.tile([0., 100.], (n, 1)),
        service=np.zeros(n+1), node_types=("depot", "sat", *(["cust"]*n)),
        customer_types=tuple(["delivery"]*n), truck_distance=td2,
        drone_distance=dd2,
    )
    paths = [[0, 1+i, 0] for i in range(n)]
    multiple = evaluate_routes(paths, larger)
    tours = multiple["routes"]["truck_tours"]
    assert len(tours) == 2
    assert all(t["max_load"] <= larger.truck_capacity for t in tours)
    assert sum(t["load"] for t in tours) == 110.0


def test_article_objectives_and_battery_constraint_coefficients():
    instance = _known_instance()
    result = evaluate_routes([[0, 2, 3, 4, 0]], instance)
    expected_f1 = (len(result["routes"]["truck_tours"])*instance.truck_cost
                   + len(result["routes"]["drone_routes"])*instance.drone_cost)
    expected_f2 = (result["truck_distance"]*0.1286
                   + result["drone_energy"]*0.001)
    assert result["f1"] == expected_f1
    assert np.isclose(result["f2"], expected_f2)
    assert instance.truck_distance_cost == 0.1286
    assert instance.drone_energy_cost == 0.001

    low_battery = replace(instance, battery=0.01)
    violated = evaluate_routes([[0, 2, 3, 4, 0]], low_battery)
    assert violated["constraints"]["battery"] > 0.0
    assert violated["CV"] > 0.0


def _single_customer_load_instance(demand, customer_type):
    return Instance(
        name=f"load-{customer_type}-{demand}",
        depot_xy=np.array([[0.0, 0.0]]),
        satellite_xy=np.array([[0.0, 0.1]]),
        customer_xy=np.array([[0.0, 0.2]]),
        demand=np.array([float(demand)]),
        windows=np.array([[0.0, 100.0]]),
        service=np.zeros(2),
        node_types=("depot", "sat", "cust"),
        customer_types=(customer_type,),
        truck_distance=np.array([[0.0, 0.1], [0.1, 0.0]]),
        drone_distance=np.array([[0.0, 0.1], [0.1, 0.0]]),
    )


def test_customer_coverage_and_explicit_route_closure_reject_invalid_plans():
    instance = _known_instance()
    missing = evaluate_routes([[0, 2, 4, 0]], instance)
    assert missing["constraints"]["customer_coverage"] == 1.0
    assert missing["CV"] > 0.0

    duplicated = evaluate_routes([[0, 2, 3, 4, 2, 0]], instance)
    assert duplicated["constraints"]["customer_coverage"] == 1.0
    assert duplicated["CV"] > 0.0

    unclosed = evaluate_routes([[0, 2, 3, 4]], instance)
    assert unclosed["constraints"]["route_closure"] == 1.0
    assert unclosed["CV"] > 0.0


def test_drone_load_flow_has_valid_boundary_and_rejects_capacity_overload():
    valid_instance = _single_customer_load_instance(10.0, "pickup")
    valid = evaluate_routes([[0, 1, 0]], valid_instance)
    assert valid["CV"] == 0.0
    assert valid["constraints"]["drone_capacity"] == 0.0
    assert valid["drone_route_details"][0]["legs"][0]["load_after"] == 10.0

    overloaded_instance = _single_customer_load_instance(10.1, "pickup")
    overloaded = evaluate_routes([[0, 1, 0]], overloaded_instance)
    assert overloaded["constraints"]["drone_capacity"] > 0.0
    assert overloaded["CV"] > 0.0

    overloaded_delivery = evaluate_routes(
        [[0, 1, 0]], _single_customer_load_instance(10.1, "delivery"))
    assert overloaded_delivery["constraints"]["drone_capacity"] > 0.0
    assert overloaded_delivery["CV"] > 0.0

    # Archive admission checks mandatory components directly, even if a
    # malformed caller supplies an inconsistent aggregate CV value.
    inconsistent = dict(valid)
    inconsistent["constraints"] = dict(valid["constraints"], battery=0.1)
    inconsistent["CV"] = 0.0
    assert not is_strictly_feasible(inconsistent)
    inconsistent_truck = dict(valid)
    inconsistent_truck["constraints"] = dict(valid["constraints"], truck_capacity=0.1)
    inconsistent_truck["CV"] = 0.0
    assert not is_strictly_feasible(inconsistent_truck)


def test_matlab_five_minute_delivery_prep_delays_launch_not_energy():
    instance = _known_instance()
    windows = instance.windows.copy()
    windows[:, 0] = 0.0
    instance = replace(instance, windows=windows)
    result = evaluate_routes([[0, 2, 3, 4, 0]], instance)
    route = result["drone_route_details"][0]

    # Truck reaches S0 at 4 min, sigma is 7 min, and two outbound delivery
    # parcels take 5 min each to prepare before the drone launches.
    assert result["routes"]["satellite_ready"][0] == 11.0
    assert route["departure_time"] == 21.0
    first_leg = route["legs"][0]
    expected_energy = (POWER_C*(5.0+3.0)**1.5
                       * (first_leg["distance"]/instance.drone_speed))
    assert first_leg["wait"] == 0.0
    assert np.isclose(first_leg["energy"], expected_energy)
    assert result["CV"] == 0.0

    # With a late first-customer deadline, the ten minutes of parcel prep
    # increase time-window violation by exactly ten minutes. They are not
    # directly charged as drone energy while the vehicle is on the ground.
    tight_windows = windows.copy()
    tight_windows[0, 1] = 10.0
    with_prep = evaluate_routes([[0, 2, 3, 4, 0]], replace(instance, windows=tight_windows))
    without_prep = evaluate_routes(
        [[0, 2, 3, 4, 0]],
        replace(instance, windows=tight_windows, satellite_load_time=0.0))
    assert with_prep["constraints"]["time_window"] == 17.0
    assert without_prep["constraints"]["time_window"] == 7.0
    assert np.isclose(with_prep["drone_energy"], without_prep["drone_energy"])

    # Even when a later customer has a positive earliest window, msecond.m
    # computes hover/wait energy from sat_ready rather than load_end.
    base = _known_instance()
    delayed_with_prep = evaluate_routes([[0, 2, 3, 4, 0]], base)
    delayed_without_prep = evaluate_routes(
        [[0, 2, 3, 4, 0]], replace(base, satellite_load_time=0.0))
    assert np.isclose(
        delayed_with_prep["drone_energy"], delayed_without_prep["drone_energy"])
