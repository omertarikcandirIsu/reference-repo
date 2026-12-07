"""CSV benchmark loader for PlatEMO's 2E-VRPLDTW instances."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import math

import numpy as np


@dataclass(frozen=True)
class Instance:
    name: str
    depot_xy: np.ndarray
    satellite_xy: np.ndarray
    customer_xy: np.ndarray
    demand: np.ndarray                 # normalized demand (CSV demand / 10)
    windows: np.ndarray                # customer [earliest, latest]
    service: np.ndarray                # satellites followed by customers
    node_types: tuple[str, ...]
    customer_types: tuple[str, ...]
    truck_distance: np.ndarray         # depot + satellite matrix, scaled / 10
    drone_distance: np.ndarray         # satellite + customer matrix, scaled / 10
    truck_speed: float = 30.0
    drone_speed: float = 10.0
    truck_capacity: float = 100.0
    drone_capacity: float = 10.0
    battery: float = 550.0
    truck_cost: float = 12.5
    drone_cost: float = 3.36
    truck_distance_cost: float = 0.1286   # PlatEMO mfirst.m coefficient
    drone_energy_cost: float = 0.001      # PlatEMO msecond.m coefficient
    satellite_load_time: float = 5.0      # time_violate.m: minutes per outbound parcel

    @property
    def n_depots(self): return len(self.depot_xy)
    @property
    def n_satellites(self): return len(self.satellite_xy)
    @property
    def n_customers(self): return len(self.customer_xy)


def _distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2) / 10.0


def load_instance(path: str | Path) -> Instance:
    """Read one PlatEMO benchmark CSV (same columns as Instance/*.csv)."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty benchmark instance: {path}")

    def numeric(row, key, default=math.nan):
        value = row.get(key, "")
        try: return float(value) if value.strip() else default
        except (AttributeError, ValueError): return default

    dep, sat, cus = [], [], []
    dem, wins, service, types = [], [], [], []
    for row in rows:
        kind = row["type"].strip().lower()
        xy = [numeric(row, "latitude"), numeric(row, "longitude")]
        if kind == "depot": dep.append(xy)
        elif kind == "sat":
            sat.append(xy); service.append(numeric(row, "service time", 0.0))
        elif kind == "cust":
            cus.append(xy)
            dem.append(numeric(row, "demand") / 10.0)
            wins.append([numeric(row, "start TW"), numeric(row, "end TW")])
            service.append(numeric(row, "service time", 0.0))
            types.append(row.get("customer type", "").strip())
    if not dep or not sat or not cus:
        raise ValueError("Instance must contain depot, satellite, and customer rows")
    d, s, c = (np.asarray(x, dtype=float) for x in (dep, sat, cus))
    truck_nodes = np.vstack((d, s))
    drone_nodes = np.vstack((s, c))
    return Instance(path.stem, d, s, c, np.asarray(dem), np.asarray(wins),
                    np.asarray(service), tuple(r["type"].strip().lower() for r in rows),
                    tuple(types), _distance(truck_nodes, truck_nodes),
                    _distance(drone_nodes, drone_nodes))
