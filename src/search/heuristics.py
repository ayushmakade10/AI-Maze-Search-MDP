from __future__ import annotations
from math import sqrt
from src.maze.grid import Cell


def manhattan(a: Cell, b: Cell) -> float:
    ar, ac = a
    br, bc = b
    return abs(ar - br) + abs(ac - bc)


def euclidean(a: Cell, b: Cell) -> float:
    ar, ac = a
    br, bc = b
    return sqrt((ar - br) ** 2 + (ac - bc) ** 2)
