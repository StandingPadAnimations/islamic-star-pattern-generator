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

from collections.abc import Callable
import copy
from dataclasses import dataclass
import enum
import math
from pathlib import Path
import queue
import shlex
import threading
import time

from . import tilings

TILINGS: dict[str, Callable[[], tilings.Tiling]] = {
    "regular_square": tilings.regular_square_tiling,
    "right_triangle": tilings.right_triangle_tiling,
    "regular_triangle": tilings.regular_triangle_tiling,
    "regular_hexagon": tilings.regular_hexagon_tiling,
}


class Command:
    pass


@dataclass
class Parameters:
    tiling: Callable[[], tilings.Tiling] = TILINGS["regular_square"]
    contact_angle_radians: float = math.radians(40)
    delta: float = 0.0
    steps: int = 1
    intersections: int = 1
    x_grid_range: int = 10
    y_grid_range: int = 10


@dataclass
class GenerateTilingCommand(Command):
    params: Parameters


@dataclass
class SaveSVGCommand(Command):
    path: Path


class View(enum.Enum):
    STARS = enum.auto()
    TILING = enum.auto()
    RAYS = enum.auto()


@dataclass
class EnableView(Command):
    view: View


@dataclass
class DisableView(Command):
    view: View


class CommandPromptWorker:
    def __init__(self) -> None:
        self.queue: queue.Queue[Command] = queue.Queue()
        self.stop_event: threading.Event = threading.Event()
        self.last_parameters: Parameters = Parameters()
        self.thread: threading.Thread | None = None

        # Copy to avoid race conditions.
        self.queue.put(GenerateTilingCommand(copy.copy(self.last_parameters)))
        self.enabled_views = {View.STARS}

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join()

    def start(self) -> None:
        self.thread = threading.Thread(target=self.command_loop)
        self.thread.start()

    def command_loop(self) -> None:
        while not self.stop_event.is_set() and (command := input("> ").strip()):
            split_command = shlex.split(command)
            match split_command:
                case ["tiling" | "t", tiling] if tiling in TILINGS:
                    self.last_parameters.tiling = TILINGS[tiling]
                    self.queue.put(
                        GenerateTilingCommand(copy.copy(self.last_parameters))
                    )
                case ["angle" | "a", "degrees" | "d", degrees] | [
                    "ad",
                    degrees,
                ]:
                    try:
                        self.last_parameters.contact_angle_radians = (
                            math.radians(float(degrees))
                        )
                    except ValueError:
                        print("Invalid angle command")
                    self.queue.put(
                        GenerateTilingCommand(copy.copy(self.last_parameters))
                    )
                case [
                    "angle" | "a",
                    "degrees" | "d",
                    "range" | "ra",
                    start_degrees,
                    end_degrees,
                ] | ["adr", start_degrees, end_degrees]:
                    try:
                        start_degrees_i = int(start_degrees)
                        end_degrees_i = int(end_degrees)
                    except ValueError:
                        print("Invalid degrees command")
                        continue
                    for a in range(start_degrees_i, end_degrees_i + 5, 5):
                        print(
                            f"Angle: {a} degrees"
                        )  # TODO: Show this in the UI
                        try:
                            self.last_parameters.contact_angle_radians = (
                                math.radians(a)
                            )
                        except:
                            print("Invalid angle command")
                        self.queue.put(
                            GenerateTilingCommand(
                                copy.copy(self.last_parameters)
                            )
                        )
                        time.sleep(0.5)
                case ["delta" | "d", delta]:
                    try:
                        self.last_parameters.delta = float(delta)
                    except ValueError:
                        print("Invalid delta command")
                    self.queue.put(
                        GenerateTilingCommand(copy.copy(self.last_parameters))
                    )
                case ["steps" | "st", steps]:
                    try:
                        self.last_parameters.steps = int(steps)
                    except ValueError:
                        print("Invalid steps command")
                        continue
                    self.queue.put(
                        GenerateTilingCommand(copy.copy(self.last_parameters))
                    )
                case ["intersections" | "i", intersections]:
                    try:
                        self.last_parameters.intersections = int(intersections)
                    except ValueError:
                        print("Invalid intersections command")
                        continue
                    self.queue.put(
                        GenerateTilingCommand(copy.copy(self.last_parameters))
                    )
                case ["range" | "ra", x_range, y_range]:
                    try:
                        self.last_parameters.x_grid_range = int(x_range)
                        self.last_parameters.y_grid_range = int(y_range)
                    except ValueError:
                        print("Invalid range command")
                    self.queue.put(
                        GenerateTilingCommand(copy.copy(self.last_parameters))
                    )
                case ["view" | "v", "stars" | "s"] | ["vs"]:
                    if View.STARS in self.enabled_views:
                        self.queue.put(DisableView(View.STARS))
                        self.enabled_views.remove(View.STARS)
                    else:
                        self.queue.put(EnableView(View.STARS))
                        self.enabled_views.add(View.STARS)
                case ["view" | "v", "tiles" | "t"] | ["vt"]:
                    if View.TILING in self.enabled_views:
                        self.queue.put(DisableView(View.TILING))
                        self.enabled_views.remove(View.TILING)
                    else:
                        self.queue.put(EnableView(View.TILING))
                        self.enabled_views.add(View.TILING)
                case ["view" | "v", "rays" | "r"] | ["vr"]:
                    if View.RAYS in self.enabled_views:
                        self.queue.put(DisableView(View.RAYS))
                        self.enabled_views.remove(View.RAYS)
                    else:
                        self.queue.put(EnableView(View.RAYS))
                        self.enabled_views.add(View.RAYS)
                case ["reset" | "re"]:
                    self.last_parameters = Parameters()
                    self.queue.put(
                        GenerateTilingCommand(copy.copy(self.last_parameters))
                    )
                case ["save" | "s", filename]:
                    self.queue.put(SaveSVGCommand(Path(filename)))
                case _:
                    print("Invalid command")
                    continue
