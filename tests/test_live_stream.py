import json
import errno
import io
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from problem import load_instance
from viz.live_server import EventBroker, make_handler, run_live_job, _raise_for_server_error


def test_live_job_writes_generation_and_route_events(tmp_path):
    instance_path = (Path(__file__).parents[1] / "PlatEMO-2EVRPLDTW" / "Instance"
                     / "Ca1-2,3,15.csv")
    instance = load_instance(instance_path)
    event_path = tmp_path / "live_events.jsonl"
    event_path.write_text('{"event":"stale","seq":999}\n', encoding="utf-8")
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
                "nodes", "best_route", "hv_normalization_upper", "hv_reference"}
    assert required <= generations[-1].keys()
    assert generations[-1]["nodes"]
    assert generations[-1]["variant"] == "DSDE + EGECS"
    assert generations[-1]["seed"] == 23
    assert generations[-1]["use_egecs"] is True
    assert generations[-1]["use_es"] is False
    assert generations[-1]["hv_reference"] == [1.0, 1.0]
    assert len(generations[-1]["hv_normalization_upper"]) == 2
    assert generations[-1]["best_route"]["truck_edges"]
    assert generations[-1]["best_route"]["drone_edges"]
    assert generations[-1]["drone_paths"] == generations[-1]["best_route"]["drone_paths"]
    assert generations[-1]["pareto_front"]
    objective_pairs = {(round(point["f1"], 10), round(point["f2"], 10))
                       for point in generations[-1]["pareto_front"]}
    assert len(generations[-1]["pareto_front"]) == len(objective_pairs)
    assert all({"id", "f1", "f2", "FC", "OC", "nodes", "best_route", "rotation_steps",
                "distance_summary"} <= point.keys()
               for point in generations[-1]["pareto_front"])
    assert generations[-1]["best_solution_id"]
    assert generations[-1]["rotation_steps"]
    summary = generations[-1]["distance_summary"]
    assert all({"id", "type", "x", "y"} <= node.keys()
               for node in generations[-1]["nodes"])
    assert all("f1" in point and "f2" in point for point in generations[-1]["pareto_front"])
    assert all({"nodes", "best_route", "pareto_front"} <= event.keys() for event in records)
    egecs = next(event for event in records if event["event"] == "egecs")
    assert egecs["egecs_candidates"] == egecs["egecs_evaluated"]
    assert egecs["egecs_candidates"] == (egecs["egecs_granular_candidates"] +
                                           egecs["egecs_ejection_chain_candidates"])
    assert "egecs_local_stopped" in egecs and "egecs_local_front" in egecs
    steps = generations[-1]["rotation_steps"]
    assert any(step["action"] == "Delivery" for step in steps)
    assert any(step["action"] == "Pickup" for step in steps)
    assert any(step["action"] == "Recovery" for step in steps)
    assert any(step.get("delivery_drop_kg", 0) > 0 for step in steps)
    assert any(step["vehicle"] == "truck" and step.get("satellite_service_min", 0) > 0
               for step in steps)
    for path in generations[-1]["drone_paths"]:
        assert path[0].startswith("S") and path[-1].startswith("S")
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
    assert event["variant"] == "DSDE"
    assert event["use_egecs"] is False and event["use_es"] is False
    assert event["FC"] is not None and event["OC"] is not None
    assert any(step["action"] == "Delivery" for step in steps)
    assert any(step["action"] == "Pickup" for step in steps)
    assert np.allclose(summary["truck_time_min"],
                       60*np.asarray(summary["truck_distance_km"])/30.0)
    assert np.allclose(summary["drone_time_min"],
                       60*np.asarray(summary["drone_distance_km"])/10.0)


def test_live_http_serves_fresh_ui_and_jsonl_without_cache(tmp_path):
    event_path = tmp_path / "live_events.jsonl"
    event_path.write_text('{"event":"generation","seq":1}\n', encoding="utf-8")
    status = {"state": "running", "lock": threading.Lock()}
    handler = make_handler(EventBroker(), status, event_path)

    def get(path):
        fake = SimpleNamespace(path=path, headers={}, body=io.BytesIO(), response=None)
        fake.send_response = lambda code: setattr(fake, "response", code)
        fake.send_header = lambda key, value: fake.headers.__setitem__(key, value)
        fake.end_headers = lambda: None
        fake.wfile = fake.body
        handler.do_GET(fake)
        return fake

    html = get("/")
    assert html.response == 200
    assert "EGECS ve yerel Pareto ES" in html.body.getvalue().decode("utf-8")
    assert "no-store" in html.headers["Cache-Control"]
    history = get("/history")
    assert json.loads(history.body.getvalue())["events"][0]["seq"] == 1
    assert "no-store" in history.headers["Cache-Control"]


def test_live_server_reports_port_conflict_clearly(tmp_path):
    port = 8765
    try:
        _raise_for_server_error(OSError(errno.EADDRINUSE, "address already in use"), port)
    except RuntimeError as exc:
        assert f"port {port} is already in use" in str(exc)
    else:
        raise AssertionError("port conflict should be translated to a clear runtime error")


def test_live_server_explains_socket_permission_denial():
    try:
        _raise_for_server_error(OSError(errno.EPERM, "operation not permitted"), 8765)
    except RuntimeError as exc:
        assert "denied opening the dashboard's local network socket" in str(exc)
        assert "--port 8766" in str(exc)
    else:
        raise AssertionError("socket permission failures should have actionable guidance")
