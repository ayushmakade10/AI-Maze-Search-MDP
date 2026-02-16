from __future__ import annotations

from typing import Dict, Optional, List
import time

from src.common.metrics import SolveResult
from src.maze.grid import GridMaze, Cell


def dfs(maze: GridMaze) -> SolveResult:
    """
    Depth-First Search (iterative, stack-based).
    Not guaranteed to find the shortest path.
    """
    t0 = time.perf_counter()

    start = maze.start
    goal = maze.goal

    stack: List[Cell] = [start]
    parent: Dict[Cell, Optional[Cell]] = {start: None}

    nodes_expanded = 0
    max_frontier = 1

    while stack:
        if len(stack) > max_frontier:
            max_frontier = len(stack)

        cur = stack.pop()
        nodes_expanded += 1

        if cur == goal:
            break

        # Order matters for DFS path; we can keep it deterministic by sorting neighbors
        nbrs = maze.neighbors4(cur)
        # Reverse so the first neighbor ends up explored first after stack pop
        for nxt in reversed(nbrs):
            if nxt not in parent:
                parent[nxt] = cur
                stack.append(nxt)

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
        path_length = len(path) - 1

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return SolveResult(
        algo="dfs",
        path=path,
        path_length=path_length,
        nodes_expanded=nodes_expanded,
        runtime_ms=runtime_ms,
        max_frontier_size=max_frontier,
        extra=None,
    )
