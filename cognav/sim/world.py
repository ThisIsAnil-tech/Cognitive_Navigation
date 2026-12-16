"""Simulated micro-region: city graph, origin-destination pool and trip stream."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..context import TripContext
from ..map_data import CandidateRouteGenerator, build_city


@dataclass
class Trip:
    index: int
    origin: tuple
    dest: tuple
    ctx: TripContext
    now: float


class World:
    def __init__(self, n: int = 12, seed: int = 7, n_od: int = 30, min_blocks: int = 8):
        self.n = n
        self.graph = build_city(n=n, seed=seed)
        self.generator = CandidateRouteGenerator(self.graph)
        rng = np.random.default_rng(seed)
        nodes = list(self.graph.nodes)
        self.od_pool = []
        while len(self.od_pool) < n_od:
            a, b = nodes[rng.integers(len(nodes))], nodes[rng.integers(len(nodes))]
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) >= min_blocks:
                self.od_pool.append((a, b))

    def driver_anchors(self, rng: np.random.Generator):
        home, work = self.od_pool[rng.integers(len(self.od_pool))]
        return home, work

    def trips(self, rng: np.random.Generator, n_trips: int, home, work, rain_prob: float = 0.25):
        for i in range(n_trips):
            day = i // 3
            kind = rng.random()
            if kind < 0.35:
                o, d, hour, urg = home, work, rng.uniform(7.5, 9.5), rng.uniform(0.5, 1.0)
            elif kind < 0.7:
                o, d, hour, urg = work, home, rng.uniform(17, 19.5), rng.uniform(0.2, 0.7)
            else:
                o, d = self.od_pool[rng.integers(len(self.od_pool))]
                hour, urg = float(rng.choice([rng.uniform(10, 16), rng.uniform(20, 23)])), rng.uniform(0, 1)
            rain = float(rng.uniform(0.3, 1.0)) if rng.random() < rain_prob else 0.0
            ctx = TripContext(hour=float(hour), urgency=float(urg), rain=rain, night=bool(hour >= 20 or hour < 6))
            yield Trip(i, o, d, ctx, now=day * 86400.0 + hour * 3600.0)
