from dataclasses import dataclass, field
from decimal import Decimal
import math
import random
from typing import override

@dataclass(frozen=True)
class Transformation2D:
    a: Decimal
    b: Decimal
    c: Decimal

    d: Decimal
    e: Decimal
    f: Decimal

    g: Decimal
    h: Decimal
    i: Decimal

    @classmethod
    def no_transform(cls) -> 'Transformation2D':
        return cls(Decimal(1), Decimal(0), Decimal(0),
                   Decimal(0), Decimal(1), Decimal(0),
                   Decimal(0), Decimal(0), Decimal(1))

    @classmethod
    def translate(cls, dx: Decimal, dy: Decimal) -> 'Transformation2D':
        return cls(Decimal(1), Decimal(0), Decimal(dx),
                   Decimal(0), Decimal(1), Decimal(dy),
                   Decimal(0), Decimal(0), Decimal(1))

    @classmethod
    def from_radians(cls, angle: Decimal, center: 'Vector2 | None' = None) -> 'Transformation2D':
        sin = Decimal(math.sin(angle))
        cos = Decimal(math.cos(angle))
        transform = cls(cos, -sin, Decimal(0),
                   sin, cos, Decimal(0),
                   Decimal(0), Decimal(0), Decimal(1))

        if center is not None:
            translate_to_origin = cls.translate(-center.x, -center.y)
            translate_back_to_center = cls.translate(center.x, center.y)
            transform = cls.compose_matrices(transform, translate_to_origin)
            transform = cls.compose_matrices(translate_back_to_center, transform)
        return transform

    @classmethod
    def scale(cls, sx: Decimal, sy: Decimal, center: 'Vector2 | None' = None) -> 'Transformation2D':
        transform = cls(sx, Decimal(0), Decimal(0),
                   Decimal(0), sy, Decimal(0),
                   Decimal(0), Decimal(0), Decimal(1))

        if center is not None:
            translate_to_origin = cls.translate(-center.x, -center.y)
            translate_back_to_center = cls.translate(center.x, center.y)
            transform = cls.compose_matrices(transform, translate_to_origin)
            transform = cls.compose_matrices(translate_back_to_center, transform)
        return transform

    @classmethod
    def mirror_x(cls, center: 'Vector2 | None' = None) -> 'Transformation2D':
        transform = cls(Decimal(1), Decimal(0), Decimal(0),
                   Decimal(0), Decimal(-1), Decimal(0),
                   Decimal(0), Decimal(0), Decimal(1))

        if center is not None:
            translate_to_origin = cls.translate(-center.x, -center.y)
            translate_back_to_center = cls.translate(center.x, center.y)
            transform = cls.compose_matrices(transform, translate_to_origin)
            transform = cls.compose_matrices(translate_back_to_center, transform)
        return transform

    @classmethod
    def mirror_y(cls, center: 'Vector2 | None' = None) -> 'Transformation2D':
        transform = cls(Decimal(-1), Decimal(0), Decimal(0),
                   Decimal(0), Decimal(1), Decimal(0),
                   Decimal(0), Decimal(0), Decimal(1))

        if center is not None:
            translate_to_origin = cls.translate(-center.x, -center.y)
            translate_back_to_center = cls.translate(center.x, center.y)
            transform = cls.compose_matrices(transform, translate_to_origin)
            transform = cls.compose_matrices(translate_back_to_center, transform)
        return transform

    @classmethod
    def identity(cls) -> 'Transformation2D':
        return cls(Decimal(1), Decimal(0), Decimal(0),
                   Decimal(0), Decimal(1), Decimal(0),
                   Decimal(0), Decimal(0), Decimal(1))

    def apply_to_vector(self, other: 'Vector2') -> 'Vector2':
        return Vector2(self.a * other.x + self.b * other.y + self.c * other.w,
                       self.d * other.x + self.e * other.y + self.f * other.w,
                       self.g * other.x + self.h * other.y + self.i * other.w)

    @classmethod
    def compose_matrices(cls, left_matrix: 'Transformation2D', right_matrix: 'Transformation2D') -> 'Transformation2D':
        return cls(
                    # First row
                    left_matrix.a * right_matrix.a + left_matrix.b * right_matrix.d + left_matrix.c * right_matrix.g,
                    left_matrix.a * right_matrix.b + left_matrix.b * right_matrix.e + left_matrix.c * right_matrix.h,
                    left_matrix.a * right_matrix.c + left_matrix.b * right_matrix.f + left_matrix.c * right_matrix.i,

                    # Second row
                    left_matrix.d * right_matrix.a + left_matrix.e * right_matrix.d + left_matrix.f * right_matrix.g,
                    left_matrix.d * right_matrix.b + left_matrix.e * right_matrix.e + left_matrix.f * right_matrix.h,
                    left_matrix.d * right_matrix.c + left_matrix.e * right_matrix.f + left_matrix.f * right_matrix.i,

                    # Third row
                    left_matrix.g * right_matrix.a + left_matrix.h * right_matrix.d + left_matrix.i * right_matrix.g,
                    left_matrix.g * right_matrix.b + left_matrix.h * right_matrix.e + left_matrix.i * right_matrix.h,
                    left_matrix.g * right_matrix.c + left_matrix.h * right_matrix.f + left_matrix.i * right_matrix.i,
                )


@dataclass(frozen=True)
class Vector2:
    x: Decimal
    y: Decimal
    w: Decimal = field(default=Decimal(1))

    def __add__(self, other: 'Vector2') -> 'Vector2':
        return Vector2(self.x + other.x, self.y + other.y, self.w + other.w)

    def __sub__(self, other: 'Vector2') -> 'Vector2':
        return Vector2(self.x - other.x, self.y - other.y, self.w - other.w)

    def __mul__(self, scalar: Decimal) -> 'Vector2':
        return Vector2(self.x * scalar, self.y * scalar, self.w * scalar)

    def __truediv__(self, scalar: Decimal) -> 'Vector2':
        return Vector2(self.x / scalar, self.y / scalar, self.w / scalar)

    def xy(self) -> tuple[Decimal, Decimal]:
        return self.x, self.y

    def to_cartesian(self) -> tuple[Decimal, Decimal]:
        # A vector where W is
        # 0 is a directional vector,
        # which cannot easily be
        # converted to Cartesian coordinates.
        if self.w == 0:
            raise ValueError("Cannot convert a vector with a zero w component to Cartesian coordinates.")
        return self.x / self.w, self.y / self.w

    def cross(self, other: 'Vector2') -> Decimal:
        self_x, self_y = self.xy()
        other_x, other_y = other.xy()
        return self_x * other_y - self_y * other_x

    def dot(self, other: 'Vector2') -> Decimal:
        self_x, self_y = self.xy()
        other_x, other_y = other.xy()
        return self_x * other_x + self_y * other_y

    def magnitude(self) -> Decimal:
        x, y = self.xy()
        return Decimal(math.hypot(x, y))

    def normalize(self) -> 'Vector2':
        # Normalize only makes sense for
        # "directional" vectors, where W
        # is 0.
        if self.w != 0:
            raise ValueError("Cannot normalize a vector with a non-zero w component.")
        return self / self.magnitude()

    def rotate_around_center(self, radians: Decimal, center: Vector2) -> 'Vector2':
        s = Decimal(math.sin(radians))
        c = Decimal(math.cos(radians))

        translated_vector = self - center
        rotated_vector = Vector2(translated_vector.x * c - translated_vector.y * s,
                                 translated_vector.x * s + translated_vector.y * c)
        return rotated_vector + center

    @classmethod
    def origin(cls) -> 'Vector2':
        return cls(Decimal(0), Decimal(0))

@dataclass(frozen=True)
class Segment:
    start: Vector2
    end: Vector2

    def midpoint(self) -> Vector2:
        return (self.start + self.end) / Decimal(2)

    def transform(self, matrix: Transformation2D) -> 'Segment':
        return Segment(matrix.apply_to_vector(self.start), matrix.apply_to_vector(self.end))

@dataclass(frozen=True)
class Ray:
    origin: Vector2
    direction: Vector2

    def __post_init__(self):
        if self.direction.w != 0:
            raise ValueError("Cannot create a ray with a non-zero w component in the direction vector.")

    def transform(self, matrix: Transformation2D) -> 'Ray':
        return Ray(matrix.apply_to_vector(self.origin), matrix.apply_to_vector(self.direction))

    def get_intersection_with(self, ray2: Ray) -> tuple[Decimal, Vector2] | None:
        if self.origin == ray2.origin:
            return

        d = ray2.origin - self.origin
        det = self.direction.cross(ray2.direction)

        if det == 0:
            return None

        u = d.cross(ray2.direction) / det
        v = d.cross(self.direction) / det

        if u <= 1e-9 or v <= 1e-9:
            return

        cost = u + v
        point = self.origin + self.direction * u
        return cost, point

@dataclass
class Polygon:
    vertices: list[Vector2]
    segments: list[Segment]
    bounds_x: tuple[Decimal, Decimal] = field(init=False)
    bounds_y: tuple[Decimal, Decimal] = field(init=False)
    bound_rect_segments: list[Segment] = field(init=False)
    average_center: Vector2 = field(init=False)

    def __post_init__(self):
        self.bounds_x = (min(p.x for p in self.vertices), max(p.x for p in self.vertices))
        self.bounds_y = (min(p.y for p in self.vertices), max(p.y for p in self.vertices))

        # Segments are specifically in clockwise order,
        # so bounds checks can be simplified.
        self.bound_rect_segments = [
            Segment(Vector2(self.bounds_x[0], self.bounds_y[0]), Vector2(self.bounds_x[1], self.bounds_y[0])),
            Segment(Vector2(self.bounds_x[1], self.bounds_y[0]), Vector2(self.bounds_x[1], self.bounds_y[1])),
            Segment(Vector2(self.bounds_x[1], self.bounds_y[1]), Vector2(self.bounds_x[0], self.bounds_y[1])),
            Segment(Vector2(self.bounds_x[0], self.bounds_y[1]), Vector2(self.bounds_x[0], self.bounds_y[0])),
        ]
        self.average_center = Vector2(Decimal(sum(v.x for v in self.vertices) / len(self.vertices)),
                                      Decimal(sum(v.y for v in self.vertices) / len(self.vertices)))

    def transform(self, matrix: Transformation2D) -> 'Polygon':
        return Polygon([matrix.apply_to_vector(v) for v in self.vertices], [segment.transform(matrix) for segment in self.segments])

    def in_bounds(self, point: Vector2) -> bool:
        test_points: list[Vector2] = []
        for segment in self.bound_rect_segments:
            distance = random.random()
            midpoint = segment.midpoint()
            edge_dir = (segment.end - segment.start).normalize()
            outward_normal = Vector2(edge_dir.y, -edge_dir.x)
            test_points.append(Vector2(midpoint.x + (outward_normal.x * Decimal(distance)), midpoint.y + (outward_normal.y * Decimal(distance))))

        test_segments = [Segment(point, t) for t in test_points]

        # To check if segments intersect, we
        # use a simple algorithm that, given
        # two segments AB and CD, checks if
        # the points A, C, and D are the opposite
        # orientation of B, C, and D (and likewise,
        # if the orientation of A, B, and C is opposite
        # of A, B, and D). This is borrowed from
        # Bryce Boe: https://bryceboe.com/2006/10/23/line-segment-intersection-algorithm/
        def is_counterclockwise(a: Vector2, b: Vector2, c: Vector2) -> bool:
            return (c.y - a.y)*(b.x - a.x) > (b.y-a.y)*(c.x-a.x)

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
    def transform(self, matrix: Transformation2D) -> 'Polygon':
        return StarPolygon([matrix.apply_to_vector(v) for v in self.vertices],
                           [segment.transform(matrix) for segment in self.segments],
                           [vs.transform(matrix) for vs in self.purely_visible_segments],
                           [r.transform(matrix) for r in self.rays])
