"""
Implementazione propria (senza librerie di path-finding) di:
- A* con euristica di Manhattan (ammissibile e consistente)
- Uniform-Cost Search (UCS)
- Greedy Best-First Search (GBFS)
Task 2 - AI (Slide 18).
"""

from dataclasses import dataclass
import heapq
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

Coord = Tuple[int, int]
ACTIONS: List[Tuple[str, Coord]] = [
    ("n", (-1, 0)),
    ("s", (1, 0)),
    ("e", (0, 1)),
    ("w", (0, -1)),
]


@dataclass
class SearchResult:
    algorithm: str
    found: bool
    path: List[Coord]
    actions: List[str]
    path_cost: int
    expanded_nodes: int
    run_time_s: float


def manhattan(a: Coord, b: Coord) -> int:
    """
    Euristica di Manhattan: |r_a - r_b| + |c_a - c_b|.
    Ammissibile (ogni mossa cambia r o c di +-1 con costo 1) e
    Consistente (per ogni arco (n, n') di costo 1, h(n) <= 1 + h(n')).
    """
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _reconstruct(
    parent: Dict[Coord, Optional[Coord]],
    parent_act: Dict[Coord, Optional[str]],
    goal: Coord,
) -> tuple[List[Coord], List[str]]:
    path: List[Coord] = []
    acts: List[str] = []
    cur: Optional[Coord] = goal
    while cur is not None:
        path.append(cur)
        a = parent_act[cur]
        if a is not None:
            acts.append(a)
        cur = parent[cur]
    path.reverse()
    acts.reverse()
    return path, acts


def best_first_search(
    grid: np.ndarray,
    start: Coord,
    goal: Coord,
    mode: str = "astar",
) -> SearchResult:
    """
    Ricerca unificata su griglia (0=libero, 1=muro):
    - mode='astar': f(n) = g(n) + h(n)
    - mode='ucs'  : f(n) = g(n)
    - mode='gbfs' : f(n) = h(n)
    """
    if mode not in ("astar", "ucs", "gbfs"):
        raise ValueError("mode deve essere 'astar', 'ucs' o 'gbfs'")

    rows, cols = grid.shape
    t0 = time.perf_counter()

    def h(cell: Coord) -> int:
        return manhattan(cell, goal)

    def priority(g_val: int, cell: Coord) -> int:
        if mode == "ucs":
            return g_val
        if mode == "gbfs":
            return h(cell)
        return g_val + h(cell)

    # Tie-breaker deterministico con contatore
    counter = 0
    open_heap: List[Tuple[int, int, Coord]] = [(priority(0, start), counter, start)]
    g_score: Dict[Coord, int] = {start: 0}
    parent: Dict[Coord, Optional[Coord]] = {start: None}
    parent_act: Dict[Coord, Optional[str]] = {start: None}
    closed: set[Coord] = set()
    expanded = 0

    while open_heap:
        _, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        expanded += 1

        if cur == goal:
            path, acts = _reconstruct(parent, parent_act, goal)
            return SearchResult(
                algorithm=mode,
                found=True,
                path=path,
                actions=acts,
                path_cost=len(acts),
                expanded_nodes=expanded,
                run_time_s=time.perf_counter() - t0,
            )

        cur_g = g_score[cur]
        r, c = cur
        for act_name, (dr, dc) in ACTIONS:
            nr, nc = r + dr, c + dc
            nxt = (nr, nc)
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0 and nxt not in closed:
                tentative_g = cur_g + 1
                if nxt not in g_score or tentative_g < g_score[nxt]:
                    g_score[nxt] = tentative_g
                    parent[nxt] = cur
                    parent_act[nxt] = act_name
                    counter += 1
                    heapq.heappush(open_heap, (priority(tentative_g, nxt), counter, nxt))

    return SearchResult(
        algorithm=mode,
        found=False,
        path=[],
        actions=[],
        path_cost=-1,
        expanded_nodes=expanded,
        run_time_s=time.perf_counter() - t0,
    )


def astar(grid: np.ndarray, start: Coord, goal: Coord) -> SearchResult:
    return best_first_search(grid, start, goal, mode="astar")


def ucs(grid: np.ndarray, start: Coord, goal: Coord) -> SearchResult:
    return best_first_search(grid, start, goal, mode="ucs")


def gbfs(grid: np.ndarray, start: Coord, goal: Coord) -> SearchResult:
    return best_first_search(grid, start, goal, mode="gbfs")
