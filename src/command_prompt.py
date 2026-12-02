from collections.abc import Callable
import copy
from dataclasses import dataclass
from decimal import Decimal
import math
import queue
import threading
from typing import override
import shlex

from . import tilings

TILINGS: dict[str, Callable[[], tilings.Tiling]] = {
    "regular_square": tilings.regular_square_tiling,
    "right_triangle": tilings.right_triangle_tiling,
    "regular_triangle": tilings.regular_triangle_tiling,
    "regular_hexagon": tilings.regular_hexagon_tiling,
}

@dataclass
class Parameters:
    tiling: Callable[[], tilings.Tiling] = TILINGS["regular_square"]
    contact_angle_radians: Decimal = Decimal(math.radians(40))
    delta: Decimal = Decimal('0.0')
    steps: int = 1
    intersections: int = 1
    x_grid_range: int = 10
    y_grid_range: int = 10
    show_stars: bool = True
    show_rays: bool = False
    show_underlying_tiling: bool = False
    save_svg: bool = False

class CommandPromptWorker(threading.Thread):
    def __init__(self) -> None:
        super().__init__()
        self.queue: queue.Queue[Parameters] = queue.Queue()
        self.stop_event: threading.Event = threading.Event()
        self.last_parameters: Parameters = Parameters()

        # Copy to avoid race conditions.
        self.queue.put(copy.copy(self.last_parameters))

    def stop(self) -> None:
        self.stop_event.set()
        self.join()

    @override
    def run(self) -> None:
        while not self.stop_event.is_set() and (command := input("> ").strip()):
            # Don't be constantly saving SVGs
            # unless prompted to by the user.
            if self.last_parameters.save_svg:
                self.last_parameters.save_svg = False
            split_command = shlex.split(command)
            match split_command[0]:
                case 'tiling' | 't' if len(split_command) == 2:
                    self.last_parameters.tiling = TILINGS[split_command[1]]
                case 'angle' | 'a' if len(split_command) == 3:
                    if split_command[1] == 'degrees' or split_command[1] == 'd':
                        angle = math.radians(Decimal(split_command[2]))
                        self.last_parameters.contact_angle_radians = Decimal(angle)
                    else:
                        print("Invalid angle command")
                        continue
                case 'ad' if len(split_command) == 2:
                    angle = math.radians(Decimal(split_command[1]))
                    self.last_parameters.contact_angle_radians = Decimal(angle)
                case 'delta' | 'd' if len(split_command) == 2:
                    self.last_parameters.delta = Decimal(split_command[1])
                case 'steps' | 's' if len(split_command) == 2:
                    try:
                        self.last_parameters.steps = int(split_command[1])
                    except ValueError:
                        print("Invalid steps command")
                        continue
                case 'intersections' | 'i' if len(split_command) == 2:
                    try:
                        self.last_parameters.intersections = int(split_command[1])
                    except ValueError:
                        print("Invalid intersections command")
                        continue
                case 'range' | 'ra' if len(split_command) == 3:
                    try:
                        self.last_parameters.x_grid_range = int(split_command[1])
                        self.last_parameters.y_grid_range = int(split_command[2])
                    except ValueError:
                        print("Invalid range command")
                case 'view' | 'v' if len(split_command) == 2:
                    match split_command[1]:
                        case 'stars' | 's':
                            self.last_parameters.show_stars = not self.last_parameters.show_stars
                        case 'tiles' | 't':
                            self.last_parameters.show_underlying_tiling = not self.last_parameters.show_underlying_tiling
                        case 'rays' | 'r':
                            self.last_parameters.show_rays = not self.last_parameters.show_rays
                        case _:
                            print("Invalid view command")
                case 'vs':
                    self.last_parameters.show_stars = not self.last_parameters.show_stars
                case 'vt':
                    self.last_parameters.show_underlying_tiling = not self.last_parameters.show_underlying_tiling
                case 'vr':
                    self.last_parameters.show_rays = not self.last_parameters.show_rays
                case 'reset' | 're' if len(split_command) == 1:
                    self.last_parameters = Parameters()
                case 'exit' | 'quit' | 'q' if len(split_command) == 1:
                    break
                case _:
                    print("Invalid command")
                    continue

            # Copy to avoid race conditions.
            self.queue.put(copy.copy(self.last_parameters))
