from __future__ import annotations

import heapq
import time
from typing import Callable, Dict, Optional, Tuple, List

from src.common.metrics import SolveResult
from src.maze.grid import GridMaze, Cell

Heuristic = Callable[[Cell, Cell], float]


def astar(maze: GridMaze, h: Heuristic, algo_name: str) -> SolveResult:
    """
    A* Search with:
      - cost per move = 1
      - tie-break: (f, h, counter)
      - neighbor order: uses maze.neighbors4() (which we keep UDLR)
    """
    t0 = time.perf_counter()
    start, goal = maze.start, maze.goal

    # g-score (best known cost from start to node)
    g: Dict[Cell, float] = {start: 0.0}
    parent: Dict[Cell, Optional[Cell]] = {start: None}

    # priority queue items: (f, h, counter, cell)
    pq: List[Tuple[float, float, int, Cell]] = []
    counter = 0

    h0 = float(h(start, goal))
    heapq.heappush(pq, (h0, h0, counter, start))

    closed = set()

    nodes_expanded = 0
    max_frontier = 1

    while pq:
        if len(pq) > max_frontier:
            max_frontier = len(pq)

        fcur, hcur, _, cur = heapq.heappop(pq)

        if cur in closed:
            continue
        closed.add(cur)

        nodes_expanded += 1

        if cur == goal:
            break

        for nxt in maze.neighbors4(cur):  # UDLR order
            if nxt in closed:
                continue

            tentative_g = g[cur] + 1.0
            if nxt not in g or tentative_g < g[nxt]:
                g[nxt] = tentative_g
                parent[nxt] = cur
                hn = float(h(nxt, goal))
                fn = tentative_g + hn
                counter += 1
                heapq.heappush(pq, (fn, hn, counter, nxt))

    # reconstruct path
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
        algo=algo_name,
        path=path,
        path_length=path_length,
        nodes_expanded=nodes_expanded,
        runtime_ms=runtime_ms,
        max_frontier_size=max_frontier,
        extra=None,
    )
