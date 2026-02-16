from __future__ import annotations

import time
from typing import Dict, Tuple

from src.common.metrics import SolveResult
from src.maze.grid import Cell
from src.mdp.mdp_model import MazeMDP


def policy_iteration(
    mdp: MazeMDP,
    eval_epsilon: float = 1e-4,
    eval_max_sweeps: int = 100_000,
    improve_max_iters: int = 1_000,
) -> Tuple[SolveResult, Dict[Cell, str]]:
    """
    Policy Iteration with iterative policy evaluation.
    """
    t0 = time.perf_counter()

    nonterminal = [s for s in mdp.states if not mdp.is_terminal(s)]

    policy: Dict[Cell, str] = {s: mdp.actions[0] for s in nonterminal}
    V: Dict[Cell, float] = {s: 0.0 for s in mdp.states}
    V[mdp.goal] = 0.0

    improve_iters = 0
    eval_sweeps = 0
    state_updates = 0

    for _ in range(improve_max_iters):
        improve_iters += 1

        # Policy evaluation
        while eval_sweeps < eval_max_sweeps:
            eval_sweeps += 1
            delta = 0.0
            for s in nonterminal:
                old = V[s]
                a = policy[s]
                v = 0.0
                for t in mdp.transitions(s, a):
                    boot = 0.0 if t.done else mdp.gamma * V[t.next_state]
                    v += t.prob * (t.reward + boot)
                V[s] = v
                state_updates += 1
                delta = max(delta, abs(old - v))
            if delta < eval_epsilon:
                break

        # Policy improvement
        stable = True
        for s in nonterminal:
            old_a = policy[s]
            new_a = mdp.greedy_action(V, s)
            if new_a != old_a:
                policy[s] = new_a
                stable = False

        if stable:
            break

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    res = SolveResult(
        algo="policy_iteration",
        path=None,  # filled via rollouts in run_solver
        path_length=None,
        nodes_expanded=state_updates,
        runtime_ms=runtime_ms,
        max_frontier_size=None,
        extra={
            "improve_iters": improve_iters,
            "eval_sweeps": eval_sweeps,
            "eval_epsilon": float(eval_epsilon),
        },
    )
    return res, policy
