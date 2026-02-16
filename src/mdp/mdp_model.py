from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import random

from src.maze.grid import GridMaze, Cell, DIRS  # DIRS matches your maze UDLR :contentReference[oaicite:2]{index=2}

Action = str  # "U","D","L","R"

# left/right relative to intended action (90-degree slips)
LEFT_OF: Dict[Action, Action] = {"U": "L", "D": "R", "L": "D", "R": "U"}
RIGHT_OF: Dict[Action, Action] = {"U": "R", "D": "L", "L": "U", "R": "D"}


@dataclass(frozen=True)
class Transition:
    prob: float
    next_state: Cell
    reward: float
    done: bool


class MazeMDP:
    """
    MDP over cells of a walls-based GridMaze.

    Key points (matches your implementation):
      - Every (r,c) is a valid state (no separate wall-cells).
      - Movement legality is controlled by maze.walls[r][c][dir].
      - If an action is blocked by a wall or out-of-bounds -> stay in place.
      - Stochastic slip: intended / left / right probabilities.
      - Reward scheme (R1): step_cost each move unless you ENTER goal => goal_reward, terminal.
    """

    def __init__(
        self,
        maze: GridMaze,
        gamma: float = 0.95,
        step_cost: float = -0.04,
        goal_reward: float = 1.0,
        p_intended: float = 0.8,
        p_left: float = 0.1,
        p_right: float = 0.1,
    ):
        maze.validate()  # uses your walls shape checks :contentReference[oaicite:3]{index=3}
        if abs((p_intended + p_left + p_right) - 1.0) > 1e-9:
            raise ValueError("Slip probabilities must sum to 1.0")

        self.maze = maze
        self.gamma = float(gamma)
        self.step_cost = float(step_cost)
        self.goal_reward = float(goal_reward)

        self.p_intended = float(p_intended)
        self.p_left = float(p_left)
        self.p_right = float(p_right)

        # fixed order UDLR (consistent with your overall plan)
        self.actions: List[Action] = ["U", "D", "L", "R"]
        self.start = maze.start
        self.goal = maze.goal
        self.terminal = {self.goal}

        # In walls-based maze: all cells are valid states
        self.states: List[Cell] = [(r, c) for r in range(maze.rows) for c in range(maze.cols)]
        self.state_set = set(self.states)

    def is_terminal(self, s: Cell) -> bool:
        return s in self.terminal

    def _attempt_move(self, s: Cell, a: Action) -> Cell:
        """
        If wall blocks direction a, or next cell out of bounds => stay.
        Otherwise move to the neighbor.
        """
        r, c = s

        # wall present => blocked
        if self.maze.walls[r][c][a]:
            return s

        dr, dc = DIRS[a]
        nr, nc = r + dr, c + dc

        if 0 <= nr < self.maze.rows and 0 <= nc < self.maze.cols:
            return (nr, nc)

        # safety fallback (shouldn't happen if borders walls are consistent)
        return s

    def transitions(self, s: Cell, a: Action) -> List[Transition]:
        """Transition list for (s,a) with slip; aggregates probs if outcomes collide."""
        if self.is_terminal(s):
            return [Transition(prob=1.0, next_state=s, reward=0.0, done=True)]

        aL = LEFT_OF[a]
        aR = RIGHT_OF[a]

        outcomes = [
            (self.p_intended, a),
            (self.p_left, aL),
            (self.p_right, aR),
        ]

        agg: Dict[Cell, float] = {}
        for p, aa in outcomes:
            ns = self._attempt_move(s, aa)
            agg[ns] = agg.get(ns, 0.0) + p

        trans: List[Transition] = []
        for ns, p in agg.items():
            done = (ns == self.goal)
            reward = self.goal_reward if done else self.step_cost
            trans.append(Transition(prob=p, next_state=ns, reward=reward, done=done))
        return trans

    def expected_q(self, V: Dict[Cell, float], s: Cell, a: Action) -> float:
        """Q(s,a) = E[R + gamma*V(s')] with terminal handling."""
        total = 0.0
        for t in self.transitions(s, a):
            boot = 0.0 if t.done else self.gamma * V[t.next_state]
            total += t.prob * (t.reward + boot)
        return total

    def greedy_action(self, V: Dict[Cell, float], s: Cell) -> Action:
        """Argmax_a Q(s,a). Tie-break by fixed action order UDLR."""
        best_a = self.actions[0]
        best_val = self.expected_q(V, s, best_a)
        for a in self.actions[1:]:
            q = self.expected_q(V, s, a)
            if q > best_val:
                best_val = q
                best_a = a
        return best_a

    def sample_next_state(self, rng: random.Random, s: Cell, a: Action) -> Tuple[Cell, float, bool]:
        """Sample one stochastic transition according to slip probabilities."""
        if self.is_terminal(s):
            return s, 0.0, True

        r = rng.random()
        if r < self.p_intended:
            aa = a
        elif r < self.p_intended + self.p_left:
            aa = LEFT_OF[a]
        else:
            aa = RIGHT_OF[a]

        ns = self._attempt_move(s, aa)
        done = (ns == self.goal)
        reward = self.goal_reward if done else self.step_cost
        return ns, reward, done

    def rollout_policy(
        self,
        policy: Dict[Cell, Action],
        episodes: int = 50,
        rollout_seed: int = 0,
        max_steps: int = 10_000,
    ) -> Dict[str, object]:
        """
        Run stochastic rollouts of the policy and return summary stats + one example path.
        """
        rng = random.Random(rollout_seed)

        successes = 0
        steps_list: List[int] = []
        returns_list: List[float] = []

        example_path: Optional[List[Cell]] = None

        for ep in range(episodes):
            s = self.start
            total_return = 0.0
            steps = 0

            path = [s]

            while steps < max_steps and not self.is_terminal(s):
                a = policy.get(s, "U")  # fallback
                ns, reward, done = self.sample_next_state(rng, s, a)
                total_return += reward * (self.gamma ** steps)
                steps += 1
                s = ns
                path.append(s)
                if done:
                    break

            if s == self.goal:
                successes += 1
                steps_list.append(steps)
            returns_list.append(total_return)

            if ep == 0:
                example_path = path

        def mean(xs: List[float]) -> float:
            return float(sum(xs) / len(xs)) if xs else float("nan")

        def variance(xs: List[float]) -> float:
            if not xs:
                return float("nan")
            m = mean(xs)
            return float(sum((x - m) ** 2 for x in xs) / len(xs))

        out = {
            "episodes": episodes,
            "success_rate": successes / episodes if episodes > 0 else 0.0,
            "avg_steps_success": mean([float(x) for x in steps_list]) if steps_list else None,
            "std_steps_success": (variance([float(x) for x in steps_list]) ** 0.5) if steps_list else None,
            "avg_return": mean(returns_list),
            "example_path": example_path,
        }
        return out
