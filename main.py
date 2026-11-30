from dataclasses import dataclass
from decimal import Decimal, DivisionByZero, InvalidOperation, getcontext
import itertools
import math

import cairo

from src import tilings
from src import geometry_types as gt

X_GRID_RANGE = 10
Y_GRID_RANGE = 10
ZOOM_OUT = 2

VIEW_X_GRID_RANGE = 1000
VIEW_Y_GRID_RANGE = 1000

# Star pattern parameters
# TODO: Make this command line arguments
CONTACT_ANGLE = Decimal(math.radians(60))
DELTA = Decimal('0.0')
STEPS = 1
INTERSECTIONS = 1

@dataclass(frozen=True)
class RayIntersection:
    ray1: gt.Ray
    ray2: gt.Ray
    point: gt.Vector2
    cost: Decimal
    ray1_sibling: gt.Ray
    ray2_sibling: gt.Ray

# Most of this code is borrowed from a side
# project, which I decided to turn into my
# final project.
def kaplan_star_generator(polygon: gt.Polygon) -> gt.StarPolygon:
    n = len(polygon.segments)
    rays: list[tuple[gt.Ray, gt.Ray]] = []
    for i in range(n):
        segment = polygon.segments[i]
        midpoint = segment.midpoint()

        edge_dir = (segment.end - segment.start).normalize()
        origin_a = midpoint - (edge_dir * DELTA)
        origin_b = midpoint + (edge_dir * DELTA)

        # Rotate by 90 degrees to get the normal
        inward_normal = gt.Vector2(edge_dir.y, -edge_dir.x, Decimal(0))
        if not polygon.in_bounds(midpoint + inward_normal * Decimal(0.01)):
            inward_normal = gt.Vector2(-edge_dir.y, edge_dir.x, Decimal(0))

        sin_of_angle = Decimal(math.sin(CONTACT_ANGLE))
        cos_of_angle = Decimal(math.cos(CONTACT_ANGLE))
        direction_a = (edge_dir * cos_of_angle) + (inward_normal * sin_of_angle)
        direction_b = (edge_dir * -cos_of_angle) + (inward_normal * sin_of_angle)

        rays.append((gt.Ray(origin_a, direction_a), gt.Ray(origin_b, direction_b)))

    intersections: list[RayIntersection] = []
    for (ray1, ray2), (ray3, ray4) in itertools.combinations(rays, 2):
        test_rays = [
                (ray1, ray3, ray2, ray4),
                (ray1, ray4, ray2, ray3),
                (ray2, ray3, ray1, ray4),
                (ray2, ray4, ray1, ray3),
            ]
        for r1, r2, r1_sibling, r2_sibling in test_rays:
            res = r1.get_intersection_with(r2)
            if not res:
                continue
            cost, point = res

            if not polygon.in_bounds(point):
                continue
            intersections.append(RayIntersection(r1, r2, point, cost, r1_sibling, r2_sibling))

    intersections.sort(key=lambda x: x.cost)
    star_segments: list[tuple[gt.Segment, bool]] = []
    star_points: list[gt.Vector2] = []
    encountered_rays: dict[gt.Ray, int] = {}
    for intersection in intersections:
        ray1_encounters = encountered_rays.get(intersection.ray1, 0)
        ray2_encounters = encountered_rays.get(intersection.ray2, 0)

        if ray1_encounters == INTERSECTIONS or ray2_encounters == INTERSECTIONS:
            continue

        try:
            ray1_intersection_slope = (intersection.point.y - intersection.ray1.origin.y) / (intersection.point.x - intersection.ray1.origin.x)
        except (DivisionByZero, InvalidOperation):
            ray1_intersection_slope = 0
        try:
            ray2_intersection_slope = (intersection.ray2.origin.y - intersection.point.y) / (intersection.ray2.origin.x - intersection.point.x)
        except (DivisionByZero, InvalidOperation):
            ray2_intersection_slope = 0

        points_colinear = (ray1_intersection_slope == ray2_intersection_slope)
        if not points_colinear:
            star_points.append(intersection.point)

        if DELTA == 0.0:
            if not points_colinear:
                ray1_segment = gt.Segment(intersection.ray1.origin, intersection.point)
                ray2_segment = gt.Segment(intersection.ray2.origin, intersection.point)
                star_segments.append((ray1_segment, True))
                star_segments.append((ray2_segment, True))
            else:
                ray_segment = gt.Segment(intersection.ray1.origin, intersection.ray2.origin)
                star_segments.append((ray_segment, True))
            star_points.append(intersection.ray1.origin)
            star_points.append(intersection.ray2.origin)

        elif DELTA > 0.0:
            res1 = intersection.ray1.get_intersection_with(intersection.ray1_sibling)
            if res1:
                _, point = res1
                star_points.append(point)
                star_segments.append((gt.Segment(intersection.ray1.origin, point), False))
                star_segments.append((gt.Segment(point, intersection.point), True))
            res2 = intersection.ray2.get_intersection_with(intersection.ray2_sibling)
            if res2:
                _, point = res2
                star_points.append(point)
                star_segments.append((gt.Segment(intersection.ray2.origin, point), False))
                star_segments.append((gt.Segment(point, intersection.point), True))

        encountered_rays[intersection.ray1] = ray1_encounters + 1
        encountered_rays[intersection.ray2] = ray2_encounters + 1

    star_segments_in_polygon = [s for s, is_p in star_segments if is_p]
    star_segments_not_in_polygon = [s for s, _ in star_segments]
    return gt.StarPolygon(star_points, star_segments_in_polygon, star_segments_not_in_polygon, [r for ray_pair in rays for r in ray_pair])

def main():
    # We use the Decimal module in the Python standard
    # library because it has more precise floats, and
    # avoids floating point woes.
    getcontext().prec = 28
    tiling = tilings.regular_hexagon_tiling()

    source_tiles = tiling.unique_tiles
    layers: list[tilings.Tiling] = []
    for s in range(0, STEPS):
        next_tiles: list[gt.Polygon] = []
        for poly in source_tiles:
            star_poly = kaplan_star_generator(poly)
            next_tiles.append(star_poly)
        new_layer = tilings.Tiling(step_x=tiling.step_x, step_y=tiling.step_y, unique_tiles=next_tiles, tiling_instructions=tiling.tiling_instructions)
        layers.append(new_layer)
        source_tiles = next_tiles
    star_tiling = tilings.LayeredTiling(step_x=tiling.step_x, step_y=tiling.step_y, unique_tiles=layers[0].unique_tiles, tiling_instructions=tiling.tiling_instructions, additional_layers=layers[1:])

    x_scale_factor, y_scale_factor = Decimal(VIEW_X_GRID_RANGE / X_GRID_RANGE), Decimal(VIEW_Y_GRID_RANGE / Y_GRID_RANGE)
    with cairo.SVGSurface("output.svg", VIEW_X_GRID_RANGE, VIEW_Y_GRID_RANGE) as surface:
        context = cairo.Context(surface)
        context.set_line_width(0.5)

        # Debug, see source tilings
        RED = (1, 0, 0)
        BLUE = (0, 0, 1)
        current_color = RED
        for tile in tiling.generate_tiling(X_GRID_RANGE, Y_GRID_RANGE):
            continue
            # Alternate per tile to make
            # debugging easier
            current_color = RED if current_color == BLUE else BLUE
            context.set_source_rgb(*current_color)
            for segment in tile.segments:
                start_x = float(segment.start.x * x_scale_factor)
                start_y = float(VIEW_Y_GRID_RANGE - (segment.start.y * y_scale_factor))
                end_x = float(segment.end.x * x_scale_factor)
                end_y = float(VIEW_Y_GRID_RANGE - (segment.end.y * y_scale_factor))
                context.move_to(start_x, start_y)
                context.line_to(end_x, end_y)
                context.stroke()

        for t in [star_tiling] + star_tiling.additional_layers:
            for poly in t.generate_tiling(X_GRID_RANGE, Y_GRID_RANGE):
                assert isinstance(poly, gt.StarPolygon)
                context.set_source_rgb(0, 0, 0)
                for segment in poly.segments + poly.purely_visible_segments:
                    # We have to flip the Y-coordinates for SVG
                    start_x = float(segment.start.x * x_scale_factor)
                    start_y = float(VIEW_Y_GRID_RANGE - (segment.start.y * y_scale_factor))
                    end_x = float(segment.end.x * x_scale_factor)
                    end_y = float(VIEW_Y_GRID_RANGE - (segment.end.y * y_scale_factor))

                    context.move_to(start_x, start_y)
                    context.line_to(end_x, end_y)
                    context.stroke()
                continue

                for ray in poly.rays:
                    current_color = RED if current_color == BLUE else BLUE
                    context.set_source_rgb(*current_color)
                    normalized_direction = ray.direction.normalize()
                    ray_end = ray.origin + (normalized_direction * Decimal(0.25))
                    start_x = float(ray.origin.x * x_scale_factor)
                    start_y = float(VIEW_Y_GRID_RANGE - (ray.origin.y * y_scale_factor))
                    end_x = float(ray_end.x * x_scale_factor)
                    end_y = float(VIEW_Y_GRID_RANGE - (ray_end.y * y_scale_factor))

                    context.move_to(start_x, start_y)
                    context.line_to(end_x, end_y)
                    context.stroke()


if __name__ == "__main__":
    main()
