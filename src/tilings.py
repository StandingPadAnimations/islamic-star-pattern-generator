from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal

from . import geometry_types as gt

@dataclass(frozen=True)
class TilingInstruction:
    index: int
    transform: gt.Transformation2D

@dataclass(frozen=True)
class Tiling:
    step_x: Decimal = Decimal(1)
    step_y: Decimal = Decimal(1)
    unique_tiles: list[gt.Polygon] = field(default_factory=list)
    tiling_instructions: list[TilingInstruction] = field(default_factory=list)

    def generate_tiling(self, x_range: int, y_range: int) -> Iterator[gt.Polygon]:
        for x in range(0, x_range):
            for y in range(0, y_range):
                offset_transform = gt.Transformation2D.translate(Decimal(x) * self.step_x, Decimal(y) * self.step_y)
                for instruction in self.tiling_instructions:
                    polygon_to_tile = self.unique_tiles[instruction.index]
                    composed_transform = gt.Transformation2D.compose_matrices(offset_transform, instruction.transform)
                    yield polygon_to_tile.transform(composed_transform)

@dataclass(frozen=True)
class LayeredTiling(Tiling):
    additional_layers: list[Tiling] = field(default_factory=list)

def regular_square_tiling() -> Tiling:
    """Create a grid of regular squares."""
    tiling = Tiling()
    x_point = Decimal(0)
    y_point = Decimal(0)
    vertex_ll = gt.Vector2(x_point, y_point)
    vertex_tl = gt.Vector2(x_point, y_point+1)
    vertex_lr = gt.Vector2(x_point+1, y_point)
    vertex_tr = gt.Vector2(x_point+1, y_point+1)
    segment_b = gt.Segment(vertex_ll, vertex_lr)
    segment_t = gt.Segment(vertex_tl, vertex_tr)
    segment_l = gt.Segment(vertex_ll, vertex_tl)
    segment_r = gt.Segment(vertex_lr, vertex_tr)
    tiling.unique_tiles.append(gt.Polygon([vertex_ll, vertex_tl, vertex_lr, vertex_tr], [segment_b, segment_t, segment_l, segment_r]))
    tiling.tiling_instructions.append(TilingInstruction(0, gt.Transformation2D.no_transform()))
    return tiling

def right_triangle_tiling() -> Tiling:
    """Create a grid of right triangles."""
    tiling = Tiling()
    x_point = Decimal(0)
    y_point = Decimal(0)
    vertex_ll = gt.Vector2(x_point, y_point)
    vertex_tl = gt.Vector2(x_point, y_point+1)
    vertex_lr = gt.Vector2(x_point+1, y_point)

    segment_a = gt.Segment(vertex_ll, vertex_tl)
    segment_b = gt.Segment(vertex_ll, vertex_lr)
    segment_c = gt.Segment(vertex_tl, vertex_lr)
    tiling.unique_tiles.append(gt.Polygon([vertex_ll, vertex_tl, vertex_lr], [segment_a, segment_b, segment_c]))

    tiling.tiling_instructions.append(TilingInstruction(0, gt.Transformation2D.no_transform()))

    translate_to_origin = gt.Transformation2D.translate(Decimal('-0.5'), Decimal('-0.5'))
    flipped_xy = gt.Transformation2D.compose_matrices(gt.Transformation2D.mirror_y(), gt.Transformation2D.mirror_x())
    translate_back = gt.Transformation2D.translate(Decimal('0.5'), Decimal('0.5'))
    transform = gt.Transformation2D.compose_matrices(flipped_xy, translate_to_origin)
    transform = gt.Transformation2D.compose_matrices(translate_back, transform)
    tiling.tiling_instructions.append(TilingInstruction(0, transform))
    return tiling

def regular_triangle_tiling() -> Tiling:
    """Create a grid of regular triangles."""
    tiling = Tiling()
    x_point = Decimal(0)
    y_point = Decimal(0)
    vertex_ll = gt.Vector2(x_point, y_point)
    vertex_tl = gt.Vector2(x_point, y_point+1)
    vertex_mr = gt.Vector2(x_point+1, y_point+Decimal('0.5'))
    segment_a = gt.Segment(vertex_ll, vertex_tl)
    segment_b = gt.Segment(vertex_tl, vertex_mr)
    segment_c = gt.Segment(vertex_mr, vertex_ll)
    tiling.unique_tiles.append(gt.Polygon([vertex_ll, vertex_tl, vertex_mr], [segment_a, segment_b, segment_c]))
    tiling.tiling_instructions.append(TilingInstruction(0, gt.Transformation2D.no_transform()))

    translated = gt.Transformation2D.translate(Decimal(0.0), Decimal(0.5))
    flipped = gt.Transformation2D.mirror_y(center=gt.Vector2(Decimal(0.5), Decimal(0.5)))
    transform = gt.Transformation2D.compose_matrices(translated, flipped)
    tiling.tiling_instructions.append(TilingInstruction(0, transform))
    return tiling

def regular_hexagon_tiling() -> Tiling:
    """Create a grid of regular hexagons."""
    tiling = Tiling(step_x=Decimal('1.5'), step_y=(Decimal(3).sqrt() / Decimal(2)))

    # Unlike the other tilings here, we're defining the hexagon
    # with its center at the origin, because it's easier that way.
    v1 = gt.Vector2(Decimal(0.5), Decimal(0))
    v2 = gt.Vector2(Decimal(0.5/2), Decimal('0.5')*Decimal(3).sqrt()/2)
    v3 = gt.Vector2(-Decimal(0.5/2), Decimal('0.5')*Decimal(3).sqrt()/2)
    v4 = gt.Vector2(-Decimal(0.5), Decimal(0))
    v5 = gt.Vector2(-Decimal(0.5/2), -Decimal('0.5')*Decimal(3).sqrt()/2)
    v6 = gt.Vector2(Decimal(0.5/2), -Decimal('0.5')*Decimal(3).sqrt()/2)

    segment_1 = gt.Segment(v1, v2)
    segment_2 = gt.Segment(v2, v3)
    segment_3 = gt.Segment(v3, v4)
    segment_4 = gt.Segment(v4, v5)
    segment_5 = gt.Segment(v5, v6)
    segment_6 = gt.Segment(v6, v1)

    tiling.unique_tiles.append(gt.Polygon([v1, v2, v3, v4, v5, v6], [segment_1, segment_2, segment_3, segment_4, segment_5, segment_6]))
    tiling.tiling_instructions.append(TilingInstruction(0, gt.Transformation2D.no_transform()))
    tiling.tiling_instructions.append(TilingInstruction(0, gt.Transformation2D.translate(Decimal('0.75'), Decimal('0.5')*Decimal(3).sqrt()/2)))

    return tiling
