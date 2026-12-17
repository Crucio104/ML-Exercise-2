"""
Generatore di labirinti riproducibili con cicli (loop), stile OGBench (1 = muro, 0 = libero).
Task 2 - AI (Slide 18).
"""

from collections import deque
import random
from typing import List, Tuple

import numpy as np

Coord = Tuple[int, int]  # (row, col)
DIRS = [(-1, 0), (1, 0), (0, 1), (0, -1)]


def gen_maze(
    rows: int,
    cols: int,
    seed: int,
    loop_prob: float = 0.18,
) -> tuple[np.ndarray, Coord, Coord]:
    """
    Genera una griglia (rows x cols) con 1=muro, 0=libero, start e goal raggiungibili,
    garantendo la presenza di loop/cicli per avere percorsi multipli da ottimizzare.
    """
    rng = random.Random(seed)
    grid = np.ones((rows, cols), dtype=np.int32)

    # 1. Randomized DFS (Recursive Backtracker) sulle celle dispari per creare uno spanning tree
    start = (1, 1)
    grid[start] = 0
    stack = [start]

    while stack:
        r, c = stack[-1]
        neighbors = []
        for dr, dc in DIRS:
            nr, nc = r + 2 * dr, c + 2 * dc
            if 1 <= nr < rows - 1 and 1 <= nc < cols - 1 and grid[nr, nc] == 1:
                neighbors.append((nr, nc, r + dr, c + dc))
        if neighbors:
            nr, nc, wr, wc = rng.choice(neighbors)
            grid[wr, wc] = 0
            grid[nr, nc] = 0
            stack.append((nr, nc))
        else:
            stack.pop()

    # 2. Aggiungi loop aprendo alcuni muri interni che separano due celle libere
    candidates = []
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            if grid[r, c] == 1:
                horiz = grid[r, c - 1] == 0 and grid[r, c + 1] == 0 and grid[r - 1, c] == 1 and grid[r + 1, c] == 1
                vert = grid[r - 1, c] == 0 and grid[r + 1, c] == 0 and grid[r, c - 1] == 1 and grid[r, c + 1] == 1
                if horiz or vert:
                    candidates.append((r, c))

    rng.shuffle(candidates)
    n_open = max(1, int(len(candidates) * loop_prob)) if candidates else 0
    for r, c in candidates[:n_open]:
        grid[r, c] = 0

    # 3. Scegli goal nella zona opposta (cella libera più vicina a (rows-2, cols-2))
    free_cells = [(r, c) for r in range(1, rows - 1) for c in range(1, cols - 1) if grid[r, c] == 0]
    # Calcola distanze BFS da start per verificare raggiungibilità e scegliere un goal lontano
    dist = {start: 0}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0 and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                q.append((nr, nc))

    # Prendi la cella raggiungibile più vicina all'angolo in basso a destra (o la più distante)
    target_corner = (rows - 2, cols - 2)
    reachable = [cell for cell in free_cells if cell in dist and cell != start]
    goal = min(
        reachable,
        key=lambda cell: abs(cell[0] - target_corner[0]) + abs(cell[1] - target_corner[1]),
    )
    return grid, start, goal
