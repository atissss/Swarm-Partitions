"""Drones sweep their partitions, detect survivors and drop kits."""

import random

import matplotlib.pyplot as plt
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from .visualiser import draw

DETECT_RADIUS_M = 12.0
LINE_SPACING_M = 17.0
STEP_M = 4.0
KITS_PER_DRONE = 2


def _polygons(geom):
    return [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon" and not g.is_empty]


def coverage_path(area):
    """Back-and-forth sweep of each piece, then its perimeter to catch edge gaps."""
    path = []
    for poly in _polygons(area):
        minx, miny, maxx, maxy = poly.bounds
        y, flip = miny + LINE_SPACING_M / 2, False
        while y < maxy:
            hit = poly.intersection(LineString([(minx - 1, y), (maxx + 1, y)]))
            segs = [g for g in getattr(hit, "geoms", [hit]) if g.geom_type == "LineString" and not g.is_empty]
            segs.sort(key=lambda s: s.bounds[0], reverse=flip)
            for s in segs:
                ends = sorted(s.coords, reverse=flip)
                path += [ends[0], ends[-1]]
            y, flip = y + LINE_SPACING_M, not flip
        path += list(poly.exterior.coords)
    return path


class Drone:
    def __init__(self, drone_id, area, start):
        self.id, self.pos, self.kits = drone_id, start, KITS_PER_DRONE
        self.path = coverage_path(area)
        self.targets = []  # survivors waiting for a kit from this drone

    @property
    def busy(self):
        return bool(self.path or self.targets)

    def step(self, hidden, registry, to_meters, to_latlon, rng):
        if not self.busy:
            return
        goal = self.targets[0][1] if self.targets else self.path[0]
        dx, dy = goal[0] - self.pos[0], goal[1] - self.pos[1]
        dist = (dx * dx + dy * dy) ** 0.5
        if dist <= STEP_M:
            self.pos = goal
            if self.targets:
                registry.mark_supplied(self.targets.pop(0)[0], self.id)
            else:
                self.path.pop(0)
        else:
            self.pos = (self.pos[0] + dx / dist * STEP_M, self.pos[1] + dy / dist * STEP_M)

        for point in hidden:
            if Point(self.pos).distance(Point(point)) <= DETECT_RADIUS_M:
                lon, lat = to_latlon.transform(*point)
                survivor, is_new = registry.report_detection(lat, lon, round(rng.uniform(0.7, 0.95), 2), self.id)
                if is_new and self.kits:
                    self.kits -= 1  # reserved for this survivor
                    self.targets.append((survivor, point))


def place_survivors(areas, count, rng):
    union = unary_union(areas)
    minx, miny, maxx, maxy = union.bounds
    points = []
    while len(points) < count:
        p = (rng.uniform(minx, maxx), rng.uniform(miny, maxy))
        if union.contains(Point(p)):
            points.append(p)
    return points


def run_simulation(*, partitions, predetermined_nogo, dynamic_nogo, registry,
                   to_meters, to_latlon, home_point=None, n_survivors=10, seed=42, animate=True):
    rng = random.Random(seed)
    areas = [p.difference(unary_union(dynamic_nogo)) if dynamic_nogo else p for p in partitions]
    hidden = place_survivors(areas, n_survivors, rng)
    drones = [Drone(i + 1, a, home_point or a.representative_point().coords[0])
              for i, a in enumerate(areas)]

    ax = plt.subplots(figsize=(12, 10))[1] if animate else None
    tick = 0
    while any(d.busy for d in drones):
        for d in drones:
            d.step(hidden, registry, to_meters, to_latlon, rng)
        tick += 1
        if animate and (tick % 4 == 0 or not any(d.busy for d in drones)):
            draw(ax, partitions=partitions, predetermined_nogo=predetermined_nogo,
                 dynamic_nogo=dynamic_nogo, n_parts=len(partitions), home_point=home_point)
            for s in registry.survivors:
                x, y = to_meters.transform(s.longitude, s.latitude)
                ax.scatter(x, y, marker="*", s=220, c="green" if s.supplied else "orange",
                           edgecolors="black", zorder=9)
                ax.annotate(f"S{s.id}", (x, y), zorder=10)
            for d in drones:
                ax.scatter(*d.pos, marker="^", s=90, c="black", zorder=11)
                ax.annotate(f"D{d.id} kits:{d.kits}", d.pos, zorder=11)
            done = sum(s.supplied for s in registry.survivors)
            ax.set_title(f"Detected {len(registry.survivors)}  |  Supplied {done}  "
                         "(orange = detected, green = supplied)")
            plt.pause(0.01)

    print(f"[sim] Done: {len(registry.survivors)}/{n_survivors} detected, "
          f"{sum(s.supplied for s in registry.survivors)} supplied.")
    if animate:
        plt.show()
    return hidden
