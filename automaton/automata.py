from abc import ABC, abstractmethod
import numpy as np


class AutomatonRule(ABC):
    def __init__(self, state_count: int):
        self._state_count = state_count

    @abstractmethod
    def next(self, neighbour_counts: np.ndarray, state: int) -> int:
        pass

    @property
    def state_count(self):
        return self._state_count


class CyclicRule(AutomatonRule):
    def __init__(self, state_count: int, threshold: int):
        self._threshold = threshold
        super().__init__(state_count)

    def next(self, neighbour_counts: np.ndarray, state: int) -> int:
        successor = (state + 1) % self.state_count
        if neighbour_counts[successor] >= self._threshold:
            return successor
        return state


class Automaton:
    def __init__(
        self,
        width: int,
        height: int,
        rule: AutomatonRule,
        initial_state: np.ndarray | None = None,
    ):
        self._width = width
        self._height = height
        self._rule = rule

        if initial_state is not None:
            initial_state = np.asarray(initial_state, dtype=np.int16)

            self._grid = initial_state.copy()

        else:
            self._randomize()

    def _randomize(self):
        self._grid = np.random.randint(
            0, self._rule.state_count, size=(self.height, self.width), dtype=np.int16
        )

    def step(self):
        """Compute one automaton step."""
        new_grid = np.zeros_like(self._grid)

        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

        for y in range(self._height):
            for x in range(self._width):
                neighbour_counts = np.zeros(self._rule.state_count, dtype=np.int16)

                for dy, dx in offsets:
                    ny = (y + dy) % self._height
                    nx = (x + dx) % self._width
                    s = self._grid[ny, nx]
                    neighbour_counts[s] += 1

                current_state = self._grid[y, x]
                new_grid[y, x] = self._rule.next(neighbour_counts, current_state)

        self._grid = new_grid

    @property
    def grid(self):
        return self._grid
