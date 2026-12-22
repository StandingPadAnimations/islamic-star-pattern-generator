# Copyright (C) 2026 Maryam Sheikh <maryam@standingpad.org>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

from dataclasses import dataclass, field
import random
from typing import override

import numpy as np
import numpy.typing as npt

from . import core_types as ct

type Segment = npt.NDArray[np.float64]


def create_segment(start: ct.Vector2H, end: ct.Vector2H) -> Segment:
    return np.array([start, end], dtype=np.float64)


@dataclass(frozen=True)
class Ray:
    origin: ct.Vector2H
    direction: ct.Vector2H

    def __post_init__(self):
        if self.direction[2] != 0:
            raise ValueError(
                "Cannot create a ray with a non-zero w component in the direction vector."
            )

    def __hash__(self) -> int:
        return hash((self.origin.tobytes(), self.direction.tobytes()))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Ray):
            return NotImplemented
        return np.array_equal(self.origin, other.origin) and np.array_equal(
            self.direction, other.direction
        )

    def transform(self, matrix: ct.Matrix2H) -> "Ray":
        return Ray(matrix @ self.origin, matrix @ self.direction)

    def get_intersection_with(
        self, ray2: Ray
    ) -> tuple[float, ct.Vector2H] | None:
        if np.array_equal(self.origin, ray2.origin):
            return

        d = ray2.origin - self.origin
        det = ct.cross(self.direction, ray2.direction)

        if np.isclose(det, 0.0):
            return None

        u = ct.cross(d, ray2.direction) / det
        v = ct.cross(d, self.direction) / det

        eps = 1e-9
        if u <= eps or v <= eps:
            return

        cost = u + v
        point = self.origin + self.direction * u
        return cost, point


@dataclass
class Polygon:
    vertices: npt.NDArray[np.float64]
    segments: npt.NDArray[np.float64]
    min_xy: npt.NDArray[np.float64] = field(init=False)
    max_xy: npt.NDArray[np.float64] = field(init=False)
    bound_rect_segments: npt.NDArray[np.float64] = field(init=False)
    average_center: ct.Vector2H = field(init=False)

    def __post_init__(self):
        self.min_xy = np.min(self.vertices[:, :2], axis=0)
        self.max_xy = np.max(self.vertices[:, :2], axis=0)

        min_x, min_y = self.min_xy
        max_x, max_y = self.max_xy

        # Segments are specifically in clockwise order,
        # so bounds checks can be simplified.
        p0 = ct.point_vector(min_x, min_y)
        p1 = ct.point_vector(max_x, min_y)
        p2 = ct.point_vector(max_x, max_y)
        p3 = ct.point_vector(min_x, max_y)

        self.bound_rect_segments = np.array(
            [
                create_segment(p0, p1),
                create_segment(p1, p2),
                create_segment(p2, p3),
                create_segment(p3, p0),
            ]
        )
        self.average_center = self.vertices[:, :2].mean(axis=0)

    def transform(self, matrix: ct.Vector2H) -> "Polygon":
        return Polygon(
            np.einsum("ij,kj->ki", matrix, self.vertices),
            np.einsum("ij,klj->kli", matrix, self.segments),
        )

    def in_bounds(self, point: ct.Vector2H) -> bool:
        test_points: list[ct.Vector2H] = []
        for segment in self.bound_rect_segments:
            distance = random.random()
            midpoint = segment[:, :2].mean(axis=0)
            edge_dir = ct.normalize((segment[1] - segment[0]))
            outward_normal = np.array(
                [edge_dir[1], -edge_dir[0]], dtype=np.float64
            )
            test_points.append(
                ct.point_vector(
                    midpoint[0] + (outward_normal[0] * distance),
                    midpoint[1] + (outward_normal[1] * distance),
                )
            )
        test_segments = [create_segment(point, t) for t in test_points]

        # To check if segments intersect, we
        # use a simple algorithm that, given
        # two segments AB and CD, checks if
        # the points A, C, and D are the opposite
        # orientation of B, C, and D (and likewise,
        # if the orientation of A, B, and C is opposite
        # of A, B, and D). This is borrowed from
        # Bryce Boe: https://bryceboe.com/2006/10/23/line-segment-intersection-algorithm/
        def is_counterclockwise(
            a: ct.Vector2H, b: ct.Vector2H, c: ct.Vector2H
        ) -> bool:
            return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

        def segments_intersect(ab: Segment, cd: Segment) -> bool:
            return is_counterclockwise(
                ab[0], cd[0], cd[1]
            ) != is_counterclockwise(
                ab[1], cd[0], cd[1]
            ) and is_counterclockwise(
                ab[0], ab[1], cd[0]
            ) != is_counterclockwise(ab[0], ab[1], cd[1])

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
        return intersection_test_results.count(
            True
        ) > intersection_test_results.count(False)


@dataclass
class StarPolygon(Polygon):
    purely_visible_segments: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.array([])
    )
    rays: list[Ray] = field(default_factory=list)

    @override
    def transform(self, matrix: ct.Matrix2H) -> "Polygon":
        return StarPolygon(
            np.einsum("ij,kj->ki", matrix, self.vertices),
            np.einsum("ij,klj->kli", matrix, self.segments),
            np.einsum("ij,klj->kli", matrix, self.purely_visible_segments),
            [r.transform(matrix) for r in self.rays],
        )
