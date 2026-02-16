from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional

Cell = Tuple[int, int]

@dataclass
class SolveResult:
    algo: str
    path: Optional[List[Cell]]          # None if no path
    path_length: Optional[int]          # number of steps (edges), None if no path
    nodes_expanded: int
    runtime_ms: float
    max_frontier_size: Optional[int] = None
    extra: Optional[dict] = None        # e.g., VI iterations, PI iterations, gamma, etc.
