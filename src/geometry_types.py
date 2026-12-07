from dataclasses import dataclass, field
import random
from typing import override

import numpy as np

from . import core_types as ct

@dataclass(frozen=True)
class Segment:
    start: ct.Vector2H
    end: ct.Vector2H

    def midpoint(self) -> ct.Vector2H:
        return (self.start + self.end) / 2.0

    def transform(self, matrix: ct.Vector2H) -> 'Segment':
        return Segment(matrix @ self.start, matrix @ self.end)

@dataclass(frozen=True)
class Ray:
    origin: ct.Vector2H
    direction: ct.Vector2H

    def __post_init__(self):
        if self.direction[2] != 0:
            raise ValueError("Cannot create a ray with a non-zero w component in the direction vector.")

    def __hash__(self) -> int:
        return hash((self.origin.tobytes(), self.direction.tobytes()))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Ray):
            return NotImplemented
        return np.array_equal(self.origin, other.origin) and np.array_equal(self.direction, other.direction)

    def transform(self, matrix: ct.Matrix2H) -> 'Ray':
        return Ray(matrix @ self.origin, matrix @ self.direction)

    def get_intersection_with(self, ray2: Ray) -> tuple[float, ct.Vector2H] | None:
        if np.array_equal(self.origin, ray2.origin):
            return

        d = ray2.origin - self.origin
        det = ct.cross(self.direction, ray2.direction)

        if np.isclose(det, 0.0):
            return None

        u = ct.cross(d, ray2.direction) / det
        v = ct.cross(d, self.direction) / det

        if np.isclose(u, 0.0) or np.isclose(v, 0.0):
            return

        cost = u + v
        point = self.origin + self.direction * u
        return cost, point

@dataclass
class Polygon:
    vertices: list[ct.Vector2H]
    segments: list[Segment]
    bounds_x: tuple[float, float] = field(init=False)
    bounds_y: tuple[float, float ] = field(init=False)
    bound_rect_segments: list[Segment] = field(init=False)
    average_center: ct.Vector2H = field(init=False)

    def __post_init__(self):
        self.bounds_x = (min(p[0] for p in self.vertices), max(p[0] for p in self.vertices))
        self.bounds_y = (min(p[1] for p in self.vertices), max(p[1] for p in self.vertices))

        # Segments are specifically in clockwise order,
        # so bounds checks can be simplified.
        self.bound_rect_segments = [
            Segment(ct.point_vector(self.bounds_x[0], self.bounds_y[0]),
                    ct.point_vector(self.bounds_x[1], self.bounds_y[0])),
            Segment(ct.point_vector(self.bounds_x[1], self.bounds_y[0]),
                    ct.point_vector(self.bounds_x[1], self.bounds_y[1])),
            Segment(ct.point_vector(self.bounds_x[1], self.bounds_y[1]),
                    ct.point_vector(self.bounds_x[0], self.bounds_y[1])),
            Segment(ct.point_vector(self.bounds_x[0], self.bounds_y[1]),
                    ct.point_vector(self.bounds_x[0], self.bounds_y[0]))
        ]

        self.average_center = np.array([sum(p[0] for p in self.vertices) / len(self.vertices),
                                        sum(p[1] for p in self.vertices) / len(self.vertices)])

    def transform(self, matrix: ct.Vector2H) -> 'Polygon':
        return Polygon([matrix @ v for v in self.vertices], [segment.transform(matrix) for segment in self.segments])

    def in_bounds(self, point: ct.Vector2H) -> bool:
        test_points: list[ct.Vector2H] = []
        for segment in self.bound_rect_segments:
            distance = random.random()
            midpoint = segment.midpoint()
            edge_dir = ct.normalize((segment.end - segment.start))
            outward_normal = np.array([edge_dir[1], -edge_dir[0]], dtype=np.float64)
            test_points.append(np.array([midpoint[0] + (outward_normal[0] * distance),
                                         midpoint[1] + (outward_normal[1] * distance)], dtype=np.float64))
        test_segments = [Segment(point, t) for t in test_points]

        # To check if segments intersect, we
        # use a simple algorithm that, given
        # two segments AB and CD, checks if
        # the points A, C, and D are the opposite
        # orientation of B, C, and D (and likewise,
        # if the orientation of A, B, and C is opposite
        # of A, B, and D). This is borrowed from
        # Bryce Boe: https://bryceboe.com/2006/10/23/line-segment-intersection-algorithm/
        def is_counterclockwise(a: ct.Vector2H, b: ct.Vector2H, c: ct.Vector2H) -> bool:
            return (c[1] - a[1])*(b[0] - a[0]) > (b[1]-a[1])*(c[0]-a[0])

        def segments_intersect(ab: Segment, cd: Segment) -> bool:
            return (is_counterclockwise(ab.start, cd.start, cd.end) != is_counterclockwise(ab.end, cd.start, cd.end)
                and is_counterclockwise(ab.start, ab.end, cd.start) != is_counterclockwise(ab.start, ab.end, cd.end))

        intersection_test_results: list[bool] = []
        for segment in test_segments:
            intersections = 0
            for poly_segment in self.segments:
                if not segments_intersect(segment, poly_segment):
                    continue
                intersections += 1

            # Odd number of intersections means
            # the point is inside the polygon.
            if intersections % 2 != 0:
                intersection_test_results.append(True)
            else:
                intersection_test_results.append(False)
        return intersection_test_results.count(True) > intersection_test_results.count(False)

@dataclass
class StarPolygon(Polygon):
    purely_visible_segments: list[Segment] = field(default_factory=list)
    rays: list[Ray] = field(default_factory=list)

    @override
    def transform(self, matrix: ct.Matrix2H) -> 'Polygon':
        return StarPolygon([matrix @ v for v in self.vertices],
                           [segment.transform(matrix) for segment in self.segments],
                           [vs.transform(matrix) for vs in self.purely_visible_segments],
                           [r.transform(matrix) for r in self.rays])
