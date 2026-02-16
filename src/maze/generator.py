from __future__ import annotations
from typing import List, Dict
import random

from .grid import GridMaze, Cell, DIRS, OPP


def _init_walls(rows: int, cols: int) -> List[List[Dict[str, bool]]]:
    # Start with all walls present
    return [[{"U": True, "D": True, "L": True, "R": True} for _ in range(cols)] for _ in range(rows)]


def generate_maze(rows: int, cols: int, seed: int, braid: float = 0.10) -> GridMaze:
    """
    Perfect maze (tree) via randomized DFS on cells (no odd/even constraints),
    then braid by removing a few extra walls to create loops.
    """
    if rows < 2 or cols < 2:
        raise ValueError("rows and cols must be >= 2")

    rng = random.Random(seed)
    walls = _init_walls(rows, cols)

    start: Cell = (0, 0)
    goal: Cell = (rows - 1, cols - 1)

    visited = [[False] * cols for _ in range(rows)]
    stack = [start]
    visited[start[0]][start[1]] = True

    # --- Perfect maze carving (DFS backtracker) ---
    while stack:
        r, c = stack[-1]

        # collect unvisited neighbors
        candidates = []
        for d, (dr, dc) in DIRS.items():
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                candidates.append((d, nr, nc))

        if not candidates:
            stack.pop()
            continue

        d, nr, nc = rng.choice(candidates)

        # Remove wall between current cell and neighbor
        walls[r][c][d] = False
        walls[nr][nc][OPP[d]] = False

        visited[nr][nc] = True
        stack.append((nr, nc))

    maze = GridMaze(rows=rows, cols=cols, walls=walls, start=start, goal=goal)

    # --- Braiding: remove extra walls to add loops ---
    # We'll remove some walls between adjacent cells that are still closed.
    # Keep it conservative to not "destroy" the maze.
    if braid > 0:
        # try a number of random wall-removals proportional to grid size
        attempts = int(braid * rows * cols * 2)
        for _ in range(attempts):
            r = rng.randrange(rows)
            c = rng.randrange(cols)
            d = rng.choice(list(DIRS.keys()))
            dr, dc = DIRS[d]
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                # if wall exists, remove it to create an extra connection (loop)
                if maze.walls[r][c][d]:
                    maze.walls[r][c][d] = False
                    maze.walls[nr][nc][OPP[d]] = False

    return maze
