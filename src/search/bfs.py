from __future__ import annotations

from collections import deque
from typing import Dict, Optional
import time

from src.common.metrics import SolveResult
from src.maze.grid import GridMaze, Cell


def bfs(maze: GridMaze) -> SolveResult:
    """
    Breadth-First Search on an unweighted graph (grid with walls).
    Guarantees shortest path in number of steps if a path exists.
    """
    t0 = time.perf_counter()

    start = maze.start
    goal = maze.goal

    q = deque([start])
    parent: Dict[Cell, Optional[Cell]] = {start: None}

    nodes_expanded = 0
    max_frontier = 1

    while q:
        if len(q) > max_frontier:
            max_frontier = len(q)

        cur = q.popleft()
        nodes_expanded += 1

        if cur == goal:
            break

        for nxt in maze.neighbors4(cur):
            if nxt not in parent:  # not visited
                parent[nxt] = cur
                q.append(nxt)

    # Reconstruct path if goal reached
    path = None
    path_length = None
    if goal in parent:
        rev = []
        cur = goal
        while cur is not None:
            rev.append(cur)
            cur = parent[cur]
        rev.reverse()
        path = rev
        path_length = len(path) - 1  # number of moves (edges)

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return SolveResult(
        algo="bfs",
        path=path,
        path_length=path_length,
        nodes_expanded=nodes_expanded,
        runtime_ms=runtime_ms,
        max_frontier_size=max_frontier,
        extra=None,
    )
