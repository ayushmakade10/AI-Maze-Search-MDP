from __future__ import annotations
from typing import List, Tuple, Optional, Set

from src.maze.grid import GridMaze, Cell


def render_maze_ascii(maze: GridMaze, path: Optional[List[Cell]] = None) -> str:
    """
    Proper maze rendering using walls.
    Output size is (2*rows+1) x (2*cols+1) characters.
    """
    path_set: Set[Cell] = set(path) if path else set()

    rows, cols = maze.rows, maze.cols
    out = []

    # Top border
    out.append("+" + "---+" * cols)

    for r in range(rows):
        # Row with vertical walls
        line1 = ["|"]
        for c in range(cols):
            cell = (r, c)
            if cell == maze.start:
                inside = " S "
            elif cell == maze.goal:
                inside = " G "
            elif cell in path_set:
                inside = " * "
            else:
                inside = "   "

            # Right wall?
            right_wall = maze.walls[r][c]["R"]
            line1.append(inside + ("|" if right_wall else " "))
        out.append("".join(line1))

        # Row with horizontal walls (bottom of cells)
        line2 = ["+"]
        for c in range(cols):
            bottom_wall = maze.walls[r][c]["D"]
            line2.append(("---" if bottom_wall else "   ") + "+")
        out.append("".join(line2))

    return "\n".join(out)
