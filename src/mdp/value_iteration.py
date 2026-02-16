from __future__ import annotations

import time
from typing import Dict

from src.common.metrics import SolveResult
from src.maze.grid import Cell
from src.mdp.mdp_model import MazeMDP


def value_iteration(mdp: MazeMDP, epsilon: float = 1e-4, max_iters: int = 100_000) -> SolveResult:
    """
    Value Iteration for the MDP.
    Stops when max_s |V_new(s) - V_old(s)| < epsilon.
    """
    t0 = time.perf_counter()

    V: Dict[Cell, float] = {s: 0.0 for s in mdp.states}
    V[mdp.goal] = 0.0

    nonterminal = [s for s in mdp.states if not mdp.is_terminal(s)]

    iters = 0
    state_updates = 0

    while iters < max_iters:
        iters += 1
        delta = 0.0

        for s in nonterminal:
            old = V[s]
            best = mdp.expected_q(V, s, mdp.actions[0])
            for a in mdp.actions[1:]:
                q = mdp.expected_q(V, s, a)
                if q > best:
                    best = q
            V[s] = best
            state_updates += 1
            delta = max(delta, abs(old - best))

        if delta < epsilon:
            break

    policy = {s: mdp.greedy_action(V, s) for s in nonterminal}

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return SolveResult(
        algo="value_iteration",
        path=None,  # we’ll fill via rollouts in run_solver
        path_length=None,
        nodes_expanded=state_updates,
        runtime_ms=runtime_ms,
        max_frontier_size=None,
        extra={
            "iterations": iters,
            "epsilon": float(epsilon),
        },
    ), policy
