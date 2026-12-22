import math

import numpy as np
import numpy.typing as npt

type Vector2H = npt.NDArray[np.float64]
type Matrix2H = npt.NDArray[np.float64]


def origin_vector() -> Vector2H:
    return point_vector(0.0, 0.0)


def point_vector(x: float, y: float) -> Vector2H:
    return np.array([x, y, 1.0], dtype=np.float64)


def direction_vector(x: float, y: float) -> Vector2H:
    return np.array([x, y, 0.0], dtype=np.float64)


def magnitude(v: Vector2H) -> float:
    if not np.isclose(v[2], 0.0):
        raise ValueError(f"Expected a direction vector (w=0), got w={v[2]}")
    return float(np.hypot(v[0], v[1]))


def normalize(v: Vector2H, epsilon: float = 1e-12) -> Vector2H:
    length = magnitude(v)
    if np.isclose(length, 0.0, rtol=0.0, atol=epsilon):
        raise ValueError("Cannot normalize a 0-length vector")
    return np.array([v[0] / length, v[1] / length, 0.0], dtype=np.float64)


def dot(v1: Vector2H, v2: Vector2H) -> float:
    if not (np.isclose(v1[2], 0.0) and np.isclose(v2[2], 0.0)):
        raise ValueError(f"Expected direction vectors (w=0) for dot product")
    return float(v1[0] * v2[0] + v1[1] * v2[1])


def cross(v1: Vector2H, v2: Vector2H) -> float:
    if not (np.isclose(v1[2], 0.0) and np.isclose(v2[2], 0.0)):
        raise ValueError(f"Expected direction vectors (w=0) for cross product")
    return float(v1[0] * v2[1] - v1[1] * v2[0])


def identity_matrix() -> Matrix2H:
    return np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def translate(dx: float, dy: float) -> Matrix2H:
    return np.array(
        [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def from_radians(angle: float, center: Vector2H | None = None) -> Matrix2H:
    sin = math.sin(angle)
    cos = math.cos(angle)
    transform = np.array(
        [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    if center is not None:
        transform = (
            translate(center[0], center[1])
            @ transform
            @ translate(-center[0], -center[1])
        )
    return transform


def scale(sx: float, sy: float, center: Vector2H | None = None) -> Matrix2H:
    transform = np.array(
        [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    if center is not None:
        transform = (
            translate(center[0], center[1])
            @ transform
            @ translate(-center[0], -center[1])
        )
    return transform


def mirror_x(center: Vector2H | None = None) -> Matrix2H:
    transform = np.array(
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    if center is not None:
        transform = (
            translate(center[0], center[1])
            @ transform
            @ translate(-center[0], -center[1])
        )
    return transform


def mirror_y(center: Vector2H | None = None) -> Matrix2H:
    transform = np.array(
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    if center is not None:
        transform = (
            translate(center[0], center[1])
            @ transform
            @ translate(-center[0], -center[1])
        )
    return transform
