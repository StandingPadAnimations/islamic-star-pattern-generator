from dataclasses import dataclass
from decimal import Decimal
import math
import queue
import threading
from typing import override

@dataclass
class Parameters:
    contact_angle_radians: Decimal = Decimal(math.radians(60))
    delta: Decimal = Decimal('0.0')
    steps: int = 1
    intersections: int = 1
    x_grid_range: int = 10
    y_grid_range: int = 10

class CommandPromptWorker(threading.Thread):
    def __init__(self) -> None:
        super().__init__()
        self.queue: queue.Queue[Parameters] = queue.Queue()
        self.stop_event: threading.Event = threading.Event()
        self.last_parameters: Parameters = Parameters()
        self.queue.put(self.last_parameters)

    def stop(self) -> None:
        self.stop_event.set()
        self.join()

    @override
    def run(self) -> None:
        while not self.stop_event.is_set() and (command := input("> ").strip()):
            split_command = command.split()
            match split_command[0]:
                case 'angle' | 'a' if len(split_command) == 3:
                    if split_command[1] == 'degrees' or split_command[1] == 'd':
                        self.last_parameters.contact_angle_radians = Decimal(math.radians(Decimal(split_command[2])))
                    else:
                        print("Invalid angle command")
                        continue
                case 'ad' if len(split_command) == 2:
                    self.last_parameters.delta = Decimal(split_command[1])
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
                case 'reset' | 're' if len(split_command) == 1:
                    self.last_parameters = Parameters()
                case 'exit' | 'quit' | 'q' if len(split_command) == 1:
                    break
                case _:
                    print("Invalid command")
                    continue
            self.queue.put(self.last_parameters)
