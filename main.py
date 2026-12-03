import array
from dataclasses import dataclass
from decimal import Decimal, DivisionByZero, InvalidOperation, getcontext
import itertools
import math

import cairo
import pygame
import moderngl
import numpy as np

from src import tilings
from src import geometry_types as gt
from src import command_prompt as cp

ZOOM_OUT = 2

VIEW_X_GRID_RANGE = 1000
VIEW_Y_GRID_RANGE = 1000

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
def kaplan_star_generator(polygon: gt.Polygon, params: cp.Parameters) -> gt.StarPolygon:
    n = len(polygon.segments)
    rays: list[tuple[gt.Ray, gt.Ray]] = []
    for i in range(n):
        segment = polygon.segments[i]
        midpoint = segment.midpoint()

        edge_dir = (segment.end - segment.start).normalize()
        origin_a = midpoint - (edge_dir * params.delta)
        origin_b = midpoint + (edge_dir * params.delta)

        # Rotate by 90 degrees to get the normal
        inward_normal = gt.Vector2(edge_dir.y, -edge_dir.x, Decimal(0))
        if not polygon.in_bounds(midpoint + inward_normal * Decimal(0.01)):
            inward_normal = gt.Vector2(-edge_dir.y, edge_dir.x, Decimal(0))

        sin_of_angle = Decimal(math.sin(params.contact_angle_radians))
        cos_of_angle = Decimal(math.cos(params.contact_angle_radians))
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
    exhausted_rays: set[gt.Ray] = set()
    for intersection in intersections:
        # There are two pairs of ray
        # per side, so if the set of
        # exhausted rays is 2 * number
        # of sides, that indicates we
        # have processed all possible
        # intersections.
        if len(exhausted_rays) == 2*n:
            break

        if intersection.ray1 in exhausted_rays or intersection.ray2 in exhausted_rays:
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

        if params.delta == 0.0:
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

        elif params.delta > 0.0:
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

        ray1_encounters = encountered_rays.get(intersection.ray1, 0) + 1
        ray2_encounters = encountered_rays.get(intersection.ray2, 0) + 1
        encountered_rays[intersection.ray1] = ray1_encounters
        encountered_rays[intersection.ray2] = ray2_encounters

        if ray1_encounters == params.intersections:
            exhausted_rays.add(intersection.ray1)
        if ray2_encounters == params.intersections:
            exhausted_rays.add(intersection.ray2)

    star_segments_in_polygon = [s for s, is_p in star_segments if is_p]
    all_star_segments = [s for s, _ in star_segments]
    return gt.StarPolygon(star_points, star_segments_in_polygon, all_star_segments, [r for ray_pair in rays for r in ray_pair])


FLAGS = pygame.OPENGL | pygame.DOUBLEBUF
VERTEX_SHADER = """
#version 330 core

layout (location = 0) in vec2 in_vert;
layout (location = 1) in vec2 in_texcoord;

layout (location = 2) in vec2 aP0;
layout (location = 3) in vec2 aP1;
layout (location = 4) in vec4 aColor;

uniform vec2 uResolution;
uniform float uThickness;

out vec2 vUV;
out vec4 vColor;

void main() {
    vUV = in_texcoord;
    vColor = aColor;

    vec2 dir = aP1 - aP0;
    float len = length(dir);
    vec2 tangent = (len > 0.0001) ? (dir / len) : vec2(1.0, 0.0);
    vec2 normal = vec2(-tangent.y, tangent.x);

    vec2 pixelPos = aP0 + tangent * (in_texcoord.x * len) + normal * (in_vert.y * uThickness * 0.5);
    vec2 ndc = (pixelPos / uResolution) * 2.0 - 1.0;
    ndc.y = -ndc.y;

    gl_Position = vec4(ndc, 0.0, 1.0);
}
"""

FRAGMENT_SHADER="""
#version 330 core

in vec2 vUV;
in vec4 vColor;

out vec4 FragColor;

void main() {
    float dist = abs(vUV.y * 2.0 - 1.0);
    float delta = fwidth(dist);
    float alpha = 1.0 - smoothstep(1.0 - delta, 1.0, dist);

    if (alpha <= 0.0) discard;
    FragColor = vec4(vColor.rgb, vColor.a * alpha);;
}
"""

def main():
    # We use the Decimal module in the Python standard
    # library because it has more precise floats, and
    # avoids floating point woes.
    getcontext().prec = 28 

    # Rendering
    resolution = (800, 800)
    _ = pygame.init()
    pygame.display.set_caption("Islamic Star Pattern Generator")
    screen = pygame.display.set_mode(resolution, FLAGS | pygame.RESIZABLE)
    clock = pygame.time.Clock()
    ctx = moderngl.create_context()
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
    quad_buffer = ctx.buffer(data=array.array('f', [
        -1.0, 1.0, 0.0, 0.0,
        1.0, 1.0, 1.0, 0.0,
        -1.0, -1.0, 0.0, 1.0,
        1.0, -1.0, 1.0, 1.0,
    ]))
    shader_program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)

    command_worker = cp.CommandPromptWorker()
    command_worker.start()

    is_running = True
    is_fullscreen = False
    underlying_tiling: tilings.Tiling | None = None
    star_tiling: tilings.LayeredTiling | None = None
    render_range: tuple[int, int] = (10, 10)
    enabled_views: set[cp.View] = {cp.View.STARS}
    while is_running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                is_running = False
            if event.type == pygame.VIDEORESIZE:
                resolution = (event.w, event.h)
                ctx.viewport = (0, 0, resolution[0], resolution[1])
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_F11:
                    if is_fullscreen:
                        resolution = pygame.display.get_desktop_sizes()[0]
                        flags = FLAGS | pygame.FULLSCREEN
                    else:
                        resolution = screen.size
                        flags = FLAGS | pygame.RESIZABLE
                    screen = pygame.display.set_mode(resolution, flags)
                    resolution = screen.size
                    ctx.viewport = (0, 0, resolution[0], resolution[1])
                    is_fullscreen = not is_fullscreen

        if command_worker.queue.empty():
            continue

        command = command_worker.queue.get()
        match command:
            case cp.GenerateTilingCommand(params):
                underlying_tiling = params.tiling()
                source_tiles = underlying_tiling.unique_tiles
                layers: list[tilings.Tiling] = []
                for s in range(0, params.steps):
                    next_tiles: list[gt.Polygon] = []
                    for poly in source_tiles:
                        star_poly = kaplan_star_generator(poly, params)
                        next_tiles.append(star_poly)
                    new_layer = tilings.Tiling(step_x=underlying_tiling.step_x,
                                               step_y=underlying_tiling.step_y,
                                               unique_tiles=next_tiles,
                                               tiling_instructions=underlying_tiling.tiling_instructions)
                    layers.append(new_layer)
                    source_tiles = next_tiles
                star_tiling = tilings.LayeredTiling(step_x=underlying_tiling.step_x,
                                                    step_y=underlying_tiling.step_y,
                                                    unique_tiles=layers[0].unique_tiles,
                                                    tiling_instructions=underlying_tiling.tiling_instructions,
                                                    additional_layers=layers[1:])
                render_range = (params.x_grid_range, params.y_grid_range)
            case cp.SaveSVGCommand(path):
                # TODO: Move SVG code here
                pass
            case cp.EnableView(view):
                enabled_views.add(view)
            case cp.DisableView(view):
                enabled_views.remove(view)

        if not star_tiling:
            continue

        x_scale_factor, y_scale_factor = Decimal(VIEW_X_GRID_RANGE / render_range[0]), Decimal(VIEW_Y_GRID_RANGE / render_range[1])
        sx = resolution[0] / render_range[0]
        sy = resolution[1] / render_range[1]
        ctx.clear(1.0, 1.0, 1.0)
        RED = (1.0, 0.0, 0.0, 1.0)
        BLUE = (0.0, 0.0, 1.0, 1.0)
        current_color = RED
        segments: list[tuple[float, float, float, float, float, float, float, float]] = []
        for t in [star_tiling] + star_tiling.additional_layers:
            for poly in t.generate_tiling(*render_range):
                assert isinstance(poly, gt.StarPolygon)
                if cp.View.STARS in enabled_views:
                    segments += [
                        (
                            float(segment.start.x) * sx,
                            float(segment.start.y) * sy,
                            float(segment.end.x) * sx,
                            float(segment.end.y) * sy,
                            *(0.0, 0.0, 0.0, 1.0)
                        )
                        for segment in poly.purely_visible_segments]
                if cp.View.RAYS in enabled_views:
                    for ray in poly.rays:
                        normalized_direction = ray.direction.normalize()
                        ray_end = ray.origin + (normalized_direction * Decimal(0.30))
                        segments.append(
                                (
                                    float(ray.origin.x) * sx,
                                    float(ray.origin.y) * sy,
                                    float(ray_end.x) * sx,
                                    float(ray_end.y) * sy,
                                    *current_color
                                )
                            )
                        current_color = RED if current_color == BLUE else BLUE
                shader_program["uResolution"] = resolution
                shader_program["uThickness"] = 2.0

        if cp.View.TILING in enabled_views and underlying_tiling:
            for tile in underlying_tiling.generate_tiling(*render_range):
                # Alternate per tile to make
                # debugging easier
                current_color = RED if current_color == BLUE else BLUE
                segments += [
                    (
                        float(segment.start.x) * sx,
                        float(segment.start.y) * sy,
                        float(segment.end.x) * sx,
                        float(segment.end.y) * sy,
                        *current_color
                    )
                    for segment in tile.segments]
                shader_program["uResolution"] = resolution
                shader_program["uThickness"] = 2.0

        segments_array = np.asarray(segments, dtype="f4")
        num_segments = len(segments_array)
        if not num_segments:
            continue

        instance_vbo = ctx.buffer(segments_array.tobytes())
        render_object = ctx.vertex_array(
                        shader_program,
                        [
                            (quad_buffer, '2f 2f', 'in_vert', 'in_texcoord'),
                            (instance_vbo, "2f 2f 4f/i", "aP0", "aP1", "aColor")
                        ]
                    )
        render_object.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=num_segments)
        render_object.release()
        instance_vbo.release()

        pygame.display.flip()
        _ = clock.tick(30)

    pygame.quit()
    command_worker.stop()

    return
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
