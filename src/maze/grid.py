from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict

Cell = Tuple[int, int]  # (row, col)

# Walls are stored per-cell as booleans: True means wall exists.
# We'll use 4 directions.
DIRS = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}
OPP = {"U": "D", "D": "U", "L": "R", "R": "L"}


@dataclass
class GridMaze:
    rows: int
    cols: int
    # walls[r][c] = {"U":bool,"D":bool,"L":bool,"R":bool}
    walls: List[List[Dict[str, bool]]]
    start: Cell = (0, 0)
    goal: Cell = None  # set in __post_init__

    def __post_init__(self):
        if self.goal is None:
            self.goal = (self.rows - 1, self.cols - 1)
        self.validate()

    def in_bounds(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def validate(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("rows and cols must be positive.")
        if len(self.walls) != self.rows or any(len(self.walls[r]) != self.cols for r in range(self.rows)):
            raise ValueError("walls shape must be rows x cols.")
        if not self.in_bounds(self.start) or not self.in_bounds(self.goal):
            raise ValueError("Start/goal out of bounds.")

        # Ensure each cell has all 4 keys
        for r in range(self.rows):
            for c in range(self.cols):
                w = self.walls[r][c]
                for k in ("U", "D", "L", "R"):
                    if k not in w:
                        raise ValueError("Each walls[r][c] must contain keys U,D,L,R.")

    def neighbors4(self, cell: Cell) -> List[Cell]:
        """
        Legal neighbor moves based on removed walls.
        If there is NO wall in that direction, movement is allowed.
        """
        r, c = cell
        out: List[Cell] = []
        for d, (dr, dc) in DIRS.items():
            if self.walls[r][c][d]:
                continue  # wall blocks movement
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                out.append((nr, nc))
        return out
