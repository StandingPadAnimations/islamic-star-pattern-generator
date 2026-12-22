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

from collections.abc import Iterator
from dataclasses import dataclass, field
import math

import numpy as np

from . import geometry_types as gt
from . import core_types as ct


@dataclass(frozen=True)
class TilingInstruction:
    index: int
    transform: ct.Matrix2H


@dataclass(frozen=True)
class Tiling:
    step_x: float = 1.0
    step_y: float = 1.0
    unique_tiles: list[gt.Polygon] = field(default_factory=list)
    tiling_instructions: list[TilingInstruction] = field(default_factory=list)

    def generate_tiling(
        self, x_range: int, y_range: int
    ) -> Iterator[gt.Polygon]:
        for x in range(0, x_range):
            for y in range(0, y_range):
                offset_transform = ct.translate(
                    x * self.step_x, y * self.step_y
                )
                for instruction in self.tiling_instructions:
                    polygon_to_tile = self.unique_tiles[instruction.index]
                    composed_transform = (
                        offset_transform @ instruction.transform
                    )
                    yield polygon_to_tile.transform(composed_transform)


@dataclass(frozen=True)
class LayeredTiling(Tiling):
    additional_layers: list[Tiling] = field(default_factory=list)


def regular_square_tiling() -> Tiling:
    """Create a grid of regular squares."""
    tiling = Tiling()
    x_point = 0.0
    y_point = 0.0
    vertex_ll = ct.point_vector(x_point, y_point)
    vertex_tl = ct.point_vector(x_point, y_point + 1.0)
    vertex_lr = ct.point_vector(x_point + 1.0, y_point)
    vertex_tr = ct.point_vector(x_point + 1.0, y_point + 1.0)
    segment_b = gt.create_segment(vertex_ll, vertex_lr)
    segment_t = gt.create_segment(vertex_tl, vertex_tr)
    segment_l = gt.create_segment(vertex_ll, vertex_tl)
    segment_r = gt.create_segment(vertex_lr, vertex_tr)
    tiling.unique_tiles.append(
        gt.Polygon(
            np.array([vertex_ll, vertex_tl, vertex_lr, vertex_tr]),
            np.array([segment_b, segment_t, segment_l, segment_r]),
        )
    )
    tiling.tiling_instructions.append(
        TilingInstruction(0, ct.identity_matrix())
    )
    return tiling


def right_triangle_tiling() -> Tiling:
    """Create a grid of right triangles."""
    tiling = Tiling()
    x_point = 0.0
    y_point = 0.0
    vertex_ll = ct.point_vector(x_point, y_point)
    vertex_tl = ct.point_vector(x_point, y_point + 1.0)
    vertex_lr = ct.point_vector(x_point + 1.0, y_point)

    segment_a = gt.create_segment(vertex_ll, vertex_tl)
    segment_b = gt.create_segment(vertex_ll, vertex_lr)
    segment_c = gt.create_segment(vertex_tl, vertex_lr)
    tiling.unique_tiles.append(
        gt.Polygon(
            np.array([vertex_ll, vertex_tl, vertex_lr]),
            np.array([segment_a, segment_b, segment_c]),
        )
    )
    tiling.tiling_instructions.append(
        TilingInstruction(0, ct.identity_matrix())
    )

    transform = (
        ct.translate(0.5, 0.5)
        @ ct.mirror_y()
        @ ct.mirror_x()
        @ ct.translate(-0.5, -0.5)
    )
    tiling.tiling_instructions.append(TilingInstruction(0, transform))
    return tiling


def regular_triangle_tiling() -> Tiling:
    """Create a grid of regular triangles."""
    tiling = Tiling()
    x_point = 0.0
    y_point = 0.0
    vertex_ll = ct.point_vector(x_point, y_point)
    vertex_tl = ct.point_vector(x_point, y_point + 1.0)
    vertex_mr = ct.point_vector(x_point + 1.0, y_point + 0.5)
    segment_a = gt.create_segment(vertex_ll, vertex_tl)
    segment_b = gt.create_segment(vertex_tl, vertex_mr)
    segment_c = gt.create_segment(vertex_mr, vertex_ll)
    tiling.unique_tiles.append(
        gt.Polygon(
            np.array([vertex_ll, vertex_tl, vertex_mr]),
            np.array([segment_a, segment_b, segment_c]),
        )
    )
    tiling.tiling_instructions.append(
        TilingInstruction(0, ct.identity_matrix())
    )

    transform = ct.translate(0.0, 0.5) @ ct.mirror_y(
        center=np.array([0.5, 0.5, 1.0])
    )
    tiling.tiling_instructions.append(TilingInstruction(0, transform))
    return tiling


def regular_hexagon_tiling() -> Tiling:
    """Create a grid of regular hexagons."""
    tiling = Tiling(step_x=1.5, step_y=(math.sqrt(3.0) / 2.0))

    # Unlike the other tilings here, we're defining the hexagon with its center
    # at the origin, because it's easier that way.
    v1 = ct.point_vector(0.5, 0.0)
    v2 = ct.point_vector(0.5 / 2.0, 0.5 * math.sqrt(3.0) / 2.0)
    v3 = ct.point_vector(-0.5 / 2.0, 0.5 * math.sqrt(3.0) / 2.0)
    v4 = ct.point_vector(-0.5, 0.0)
    v5 = ct.point_vector(-0.5 / 2.0, -0.5 * math.sqrt(3.0) / 2.0)
    v6 = ct.point_vector(0.5 / 2.0, -0.5 * math.sqrt(3.0) / 2.0)

    segment_1 = gt.create_segment(v1, v2)
    segment_2 = gt.create_segment(v2, v3)
    segment_3 = gt.create_segment(v3, v4)
    segment_4 = gt.create_segment(v4, v5)
    segment_5 = gt.create_segment(v5, v6)
    segment_6 = gt.create_segment(v6, v1)

    tiling.unique_tiles.append(
        gt.Polygon(
            np.array([v1, v2, v3, v4, v5, v6]),
            np.array(
                [
                    segment_1,
                    segment_2,
                    segment_3,
                    segment_4,
                    segment_5,
                    segment_6,
                ]
            ),
        )
    )
    tiling.tiling_instructions.append(
        TilingInstruction(0, ct.identity_matrix())
    )
    tiling.tiling_instructions.append(
        TilingInstruction(0, ct.translate(0.75, 0.5 * math.sqrt(3.0) / 2.0))
    )

    return tiling
