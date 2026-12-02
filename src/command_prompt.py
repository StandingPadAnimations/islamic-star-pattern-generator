from collections.abc import Callable
import copy
from dataclasses import dataclass
from decimal import Decimal
import math
import queue
import threading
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

class CommandPromptWorker:
    def __init__(self) -> None:
        self.queue: queue.Queue[Parameters] = queue.Queue()
        self.stop_event: threading.Event = threading.Event()
        self.last_parameters: Parameters = Parameters()
        self.thread: threading.Thread | None = None

        # Copy to avoid race conditions.
        self.queue.put(copy.copy(self.last_parameters))

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join()

    def start(self) -> None:
        self.thread = threading.Thread(target=self.command_loop)
        self.thread.start()

    def command_loop(self) -> None:
        while not self.stop_event.is_set() and (command := input("> ").strip()):
            # Don't be constantly saving SVGs
            # unless prompted to by the user.
            if self.last_parameters.save_svg:
                self.last_parameters.save_svg = False
            split_command = shlex.split(command)
            match split_command:
                case ['tiling' | 't', tiling] if tiling in TILINGS:
                    self.last_parameters.tiling = TILINGS[tiling]
                case ['angle' | 'a', 'degrees' | 'd', degrees] | ['ad', degrees]:
                    angle = math.radians(Decimal(degrees))
                    self.last_parameters.contact_angle_radians = Decimal(angle)
                case ['delta' | 'd', delta]:
                    self.last_parameters.delta = Decimal(delta)
                case ['steps' | 's', steps]:
                    try:
                        self.last_parameters.steps = int(steps)
                    except ValueError:
                        print("Invalid steps command")
                        continue
                case ['intersections' | 'i', intersections]:
                    try:
                        self.last_parameters.intersections = int(intersections)
                    except ValueError:
                        print("Invalid intersections command")
                        continue
                case ['range' | 'ra', x_range, y_range]:
                    try:
                        self.last_parameters.x_grid_range = int(x_range)
                        self.last_parameters.y_grid_range = int(y_range)
                    except ValueError:
                        print("Invalid range command")
                case ['view' | 'v', 'stars' | 's'] | ['vs']:
                    self.last_parameters.show_stars = not self.last_parameters.show_stars
                case ['view' | 'v', 'tiles' | 't'] | ['vt']:
                    self.last_parameters.show_underlying_tiling = not self.last_parameters.show_underlying_tiling
                case ['view' | 'v', 'rays' | 'r'] | ['vr']:
                    self.last_parameters.show_rays = not self.last_parameters.show_rays
                case ['reset' | 're']:
                    self.last_parameters = Parameters()
                case _:
                    print("Invalid command")
                    continue

            # Copy to avoid race conditions.
            self.queue.put(copy.copy(self.last_parameters))
