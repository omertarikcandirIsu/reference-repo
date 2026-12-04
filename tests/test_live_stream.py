import json
from pathlib import Path

import numpy as np

from problem import load_instance
from viz.live_server import run_live_job


def test_live_job_writes_generation_and_route_events(tmp_path):
    instance_path = (Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance"
                     / "Ca1-2,3,15.csv")
    instance = load_instance(instance_path)
    event_path = tmp_path / "live_events.jsonl"
    streamed = []

    result = run_live_job(instance, max_fe=16, seed=23, population_size=8,
                          variant="DSDE + EGECS", event_path=event_path,
                          on_event=streamed.append)

    records = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]
    generations = [event for event in records if event["event"] == "generation"]
    assert result["FE"] == 16
    assert generations and any(event["event"] == "egecs" for event in records)
    required = {"generation", "fe_used", "max_fe", "hv", "cv_zero_count",
                "epsilon", "nr", "pareto_front", "early_stopped", "stop_reason",
                "nodes", "best_route"}
    assert required <= generations[-1].keys()
    assert generations[-1]["nodes"]
    assert generations[-1]["best_route"]["truck_edges"]
    assert generations[-1]["best_route"]["drone_edges"]
    assert generations[-1]["pareto_front"]
    assert all({"id", "f1", "f2", "nodes", "best_route", "rotation_steps",
                "distance_summary"} <= point.keys()
               for point in generations[-1]["pareto_front"])
    assert generations[-1]["best_solution_id"]
    assert generations[-1]["rotation_steps"]
    summary = generations[-1]["distance_summary"]
    assert all({"id", "type", "x", "y"} <= node.keys()
               for node in generations[-1]["nodes"])
    assert all("f1" in point and "f2" in point for point in generations[-1]["pareto_front"])
    assert all({"nodes", "best_route", "pareto_front"} <= event.keys() for event in records)
    steps = generations[-1]["rotation_steps"]
    assert any(step["action"] == "Delivery" for step in steps)
    assert any(step["action"] == "Pickup" for step in steps)
    drone_steps = [step for step in steps if step["vehicle"] == "drone" and step["from_node_id"]]
    assert all(step["battery_remaining"] is not None for step in drone_steps)
    assert np.allclose(summary["truck_time_min"],
                       60*np.asarray(summary["truck_distance_km"])/summary["truck_speed_kmh"])
    assert np.allclose(summary["drone_time_min"],
                       60*np.asarray(summary["drone_distance_km"])/summary["drone_speed_kmh"])
    assert all({"step", "node_name", "node_id", "distance_km", "travel_time_min",
                "wait_min", "load_kg", "battery_remaining"} <= step.keys() for step in steps)
    assert any(event["event"] == "complete" for event in streamed)


def test_rotation_steps_and_euclidean_time_matrices_are_emitted(tmp_path):
    instance_path = (Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance"
                     / "Ca1-2,3,15.csv")
    instance = load_instance(instance_path)
    event_path = tmp_path / "rotation.jsonl"
    run_live_job(instance, max_fe=8, seed=31, population_size=8,
                 variant="DSDE", event_path=event_path)
    event = json.loads(event_path.read_text(encoding="utf-8").splitlines()[-1])

    steps = event["rotation_steps"]
    summary = event["distance_summary"]
    assert any(step["action"] == "Delivery" for step in steps)
    assert any(step["action"] == "Pickup" for step in steps)
    assert np.allclose(summary["truck_time_min"],
                       60*np.asarray(summary["truck_distance_km"])/30.0)
    assert np.allclose(summary["drone_time_min"],
                       60*np.asarray(summary["drone_distance_km"])/10.0)
