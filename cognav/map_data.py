"""Local Map Data (104) and Candidate Route generation (207).

The framework works on a locally cached road graph (no streamed map service is
required). For reproducible experiments a synthetic micro-region city is
generated: a grid of local streets, an arterial grid every few blocks and a
peripheral highway ring. Any networkx graph whose edges carry the same
attributes (length_m, speed_kmh, road_class, complexity, flood_prone) can be
plugged in instead, e.g. a graph exported from OpenStreetMap.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice

import networkx as nx
import numpy as np

from .config import ROAD_CLASSES

ROAD_PROPS = {
    #            speed km/h, complexity (intersections/turn load), rush-hour factor
    "highway": (80.0, 0.10, 1.9),
    "arterial": (50.0, 0.45, 1.3),
    "local": (30.0, 0.80, 1.1),
}


def time_bucket(hour: float) -> str:
    if 7 <= hour < 10:
        return "morning_peak"
    if 10 <= hour < 16:
        return "midday"
    if 16 <= hour < 20:
        return "evening_peak"
    return "night"


def build_city(n: int = 12, block_m: float = 400.0, arterial_every: int = 4,
               flood_frac: float = 0.15, seed: int = 0) -> nx.Graph:
    """Synthetic city: n x n grid, arterial every k blocks, highway ring."""
    rng = np.random.default_rng(seed)
    g = nx.Graph()
    for i in range(n):
        for j in range(n):
            g.add_node((i, j), pos=(j * block_m, i * block_m))

    def cls(i1, j1, i2, j2):
        on_ring = (i1 == i2 and i1 in (0, n - 1)) or (j1 == j2 and j1 in (0, n - 1))
        if on_ring:
            return "highway"
        if (i1 == i2 and i1 % arterial_every == 0) or (j1 == j2 and j1 % arterial_every == 0):
            return "arterial"
        return "local"

    for i in range(n):
        for j in range(n):
            for di, dj in ((0, 1), (1, 0)):
                i2, j2 = i + di, j + dj
                if i2 >= n or j2 >= n:
                    continue
                c = cls(i, j, i2, j2)
                speed, cplx, rush = ROAD_PROPS[c]
                length = block_m * (1.0 + 0.1 * rng.random())
                flood = c != "highway" and rng.random() < (flood_frac if c == "local" else flood_frac / 3)
                g.add_edge((i, j), (i2, j2), length_m=length, speed_kmh=speed, road_class=c,
                           complexity=float(np.clip(cplx + 0.05 * rng.standard_normal(), 0, 1)),
                           rush_factor=rush, flood_prone=bool(flood))
    return g


def edge_time_s(d: dict, hour: float) -> float:
    rush = d["rush_factor"] if time_bucket(hour) in ("morning_peak", "evening_peak") else 1.0
    return d["length_m"] / (d["speed_kmh"] / 3.6) * rush


@dataclass
class Route:
    """A candidate route (207) with the attributes the context layers consume."""

    nodes: tuple
    time_min: float
    distance_km: float
    frac: dict                 # length fraction per road class
    complexity: float          # length-weighted complexity + turn load, in [0, 1]
    turns: int
    flood_exposure: float      # fraction of length on flood-prone segments
    route_id: int = -1
    edges: frozenset = field(default_factory=frozenset)

    @property
    def route_type(self) -> str:
        return max(ROAD_CLASSES, key=lambda c: self.frac[c])

    @property
    def frac_vec(self) -> np.ndarray:
        return np.array([self.frac[c] for c in ROAD_CLASSES])

    def overlap(self, other: "Route") -> float:
        if not self.edges:
            return 0.0
        return len(self.edges & other.edges) / max(len(self.edges), 1)


def _turns(nodes) -> int:
    t = 0
    for a, b, c in zip(nodes, nodes[1:], nodes[2:]):
        d1 = (b[0] - a[0], b[1] - a[1])
        d2 = (c[0] - b[0], c[1] - b[1])
        t += d1 != d2
    return t


def route_from_nodes(g: nx.Graph, nodes, hour: float) -> Route:
    nodes = tuple(nodes)
    length = {c: 0.0 for c in ROAD_CLASSES}
    t = 0.0
    cplx = 0.0
    flood = 0.0
    edges = []
    for u, v in zip(nodes, nodes[1:]):
        d = g[u][v]
        length[d["road_class"]] += d["length_m"]
        t += edge_time_s(d, hour)
        cplx += d["complexity"] * d["length_m"]
        flood += d["length_m"] * d["flood_prone"]
        edges.append(frozenset((u, v)))
    total = sum(length.values())
    turns = _turns(nodes)
    turn_load = min(1.0, turns / max(1.0, len(nodes) / 2))
    complexity = float(np.clip(0.75 * cplx / total + 0.25 * turn_load, 0, 1))
    return Route(nodes=nodes, time_min=t / 60.0, distance_km=total / 1000.0,
                 frac={c: length[c] / total for c in ROAD_CLASSES}, complexity=complexity,
                 turns=turns, flood_exposure=flood / total, edges=frozenset(edges))


class CandidateRouteGenerator:
    """Generates a diverse plurality of candidate routes (207).

    Several cost functions (fastest, shortest, highway-favouring,
    arterial-favouring, low-complexity) plus k-shortest-time alternatives are
    combined and near-duplicates removed, so the downstream fusion has genuine
    alternatives to choose between instead of a single deterministic output.
    """

    def __init__(self, g: nx.Graph, max_routes: int = 6, dedup_overlap: float = 0.85):
        self.g = g
        self.max_routes = max_routes
        self.dedup_overlap = dedup_overlap
        self._cache: dict = {}

    def _weight(self, hour: float, kind: str):
        def w(u, v, d):
            base = edge_time_s(d, hour)
            if kind == "time":
                return base
            if kind == "distance":
                return d["length_m"]
            if kind == "highway":
                return base * (0.55 if d["road_class"] == "highway" else 1.0)
            if kind == "arterial":
                return base * (0.6 if d["road_class"] == "arterial" else 1.4)
            if kind == "calm":
                return base * (1.0 + 2.5 * d["complexity"])
            raise ValueError(kind)
        return w

    def generate(self, origin, dest, hour: float) -> list[Route]:
        key = (origin, dest, time_bucket(hour))
        if key in self._cache:
            return self._cache[key]
        paths = []
        for kind in ("time", "highway", "arterial", "calm", "distance"):
            paths.append(nx.shortest_path(self.g, origin, dest, weight=self._weight(hour, kind)))
        paths.extend(islice(nx.shortest_simple_paths(self.g, origin, dest,
                                                     weight=self._weight(hour, "time")), 3))
        routes: list[Route] = []
        for p in paths:
            r = route_from_nodes(self.g, p, hour)
            if all(max(r.overlap(q), q.overlap(r)) < self.dedup_overlap for q in routes):
                routes.append(r)
            if len(routes) >= self.max_routes:
                break
        for i, r in enumerate(routes):
            r.route_id = i
        self._cache[key] = routes
        return routes
