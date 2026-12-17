"""
Generatore parametrico di istanze Sokoban garantite risolubili (via Reverse Play).
Produce sia problemi PDDL (Modello A e Modello B, Scenari 1, 2, 3) sia il layout
per il simulatore MuJoCo.
"""

from collections import deque
from dataclasses import dataclass
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

Coord = Tuple[int, int]  # (row, col), 0-indexed

DIRS: Dict[str, Coord] = {
    "n": (-1, 0),
    "s": (1, 0),
    "e": (0, 1),
    "w": (0, -1),
}


@dataclass
class SokobanInstance:
    rows: int
    cols: int
    scenario: int
    seed: int
    walls: set[Coord]
    robot: Coord
    facing: str
    boxes: List[Coord]
    targets: List[Coord]

    def cell_name(self, r: int, c: int) -> str:
        return f"c{r + 1}_{c + 1}"

    def to_dict(self) -> dict:
        return {
            "rows": self.rows,
            "cols": self.cols,
            "scenario": self.scenario,
            "seed": self.seed,
            "walls": sorted(list(self.walls)),
            "robot": list(self.robot),
            "facing": self.facing,
            "boxes": [list(b) for b in self.boxes],
            "targets": [list(t) for t in self.targets],
        }

    def to_pddl(self, model: str) -> str:
        """Restituisce la stringa PDDL del problema per 'A' o 'B'."""
        model = model.upper()
        if model not in ("A", "B"):
            raise ValueError("model deve essere 'A' oppure 'B'")

        domain_name = "sokoban-model-a" if model == "A" else "sokoban-model-b"
        prob_name = f"sokoban-s{self.scenario}-{self.rows}x{self.cols}-b{len(self.boxes)}-seed{self.seed}-{model.lower()}"

        free_cells = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.walls
        ]
        box_set = set(self.boxes)
        sink_set = set(self.targets) if self.scenario == 2 else set()

        lines: List[str] = [
            f"(define (problem {prob_name})",
            f"  (:domain {domain_name})",
            "  (:objects",
            "    " + " ".join(self.cell_name(r, c) for r, c in free_cells) + " - cell",
            "    " + " ".join(f"b{i + 1}" for i in range(len(self.boxes))) + " - box",
            "  )",
            "  (:init",
            f"    (robot-at {self.cell_name(*self.robot)})",
        ]

        if model == "B":
            lines.append(f"    (facing {self.facing})")
            lines.append("    (turn-left n w) (turn-left w s) (turn-left s e) (turn-left e n)")
            lines.append("    (turn-right n e) (turn-right e s) (turn-right s w) (turn-right w n)")

        for i, b in enumerate(self.boxes):
            cn = self.cell_name(*b)
            lines.append(f"    (box-at b{i + 1} {cn}) (has-box {cn})")

        for cell in free_cells:
            cn = self.cell_name(*cell)
            if cell not in box_set:
                lines.append(f"    (clear {cn})")
            if cell in sink_set:
                lines.append(f"    (sink {cn})")
            else:
                lines.append(f"    (not-sink {cn})")

        # Adiacenze direzionali
        free_set = set(free_cells)
        for r, c in free_cells:
            cn1 = self.cell_name(r, c)
            for d_name, (dr, dc) in DIRS.items():
                nr, nc = r + dr, c + dc
                if (nr, nc) in free_set:
                    cn2 = self.cell_name(nr, nc)
                    lines.append(f"    (adj {cn1} {cn2} {d_name})")

        lines.append("  )")

        # Goal per scenario
        if self.scenario in (1, 3):
            goal_preds = " ".join(f"(has-box {self.cell_name(*t)})" for t in self.targets)
        else:
            goal_preds = " ".join(f"(box-delivered b{i + 1})" for i in range(len(self.boxes)))

        lines.append(f"  (:goal (and {goal_preds}))")
        lines.append(")")
        return "\n".join(lines)

    def to_mujoco_xml_bodies(self, cell_size: float = 1.0, box_size: float = 0.6,
                              box_mass: float = 1.0, box_friction: float = 0.5) -> str:
        """Genera i tag XML <body ...> per muri, casse e target (come da slide 27-28)."""
        def to_xy(r: int, c: int) -> Tuple[float, float]:
            # Centra la griglia attorno all'origine
            x = (c - (self.cols - 1) / 2.0) * cell_size
            y = ((self.rows - 1) / 2.0 - r) * cell_size
            return x, y

        xml_lines: List[str] = []
        wall_h = 0.8
        for idx, (r, c) in enumerate(sorted(self.walls)):
            wx, wy = to_xy(r, c)
            xml_lines.append(
                f'<body name="wall_{idx}" pos="{wx:.3f} {wy:.3f} {wall_h/2:.3f}" euler="0 0 0">\n'
                f'  <geom type="box" size="{cell_size/2:.3f} {cell_size/2:.3f} {wall_h/2:.3f}" rgba="0.7 0.35 0 1" />\n'
                f'</body>'
            )

        for idx, (r, c) in enumerate(self.targets):
            tx, ty = to_xy(r, c)
            xml_lines.append(
                f'<body name="target_{idx+1}" pos="{tx:.3f} {ty:.3f} {box_size/2:.3f}" euler="0 0 0">\n'
                f'  <geom type="box" size="{box_size/2:.3f} {box_size/2:.3f} {box_size/2:.3f}" rgba="0.3 0.8 0.3 0.35" contype="0" conaffinity="0" />\n'
                f'</body>'
            )

        for idx, (r, c) in enumerate(self.boxes):
            bx, by = to_xy(r, c)
            xml_lines.append(
                f'<body name="box_{idx+1}" pos="{bx:.3f} {by:.3f} {box_size/2:.3f}" euler="0 0 0">\n'
                f'  <freejoint name="box_{idx+1}_freejoint"/>\n'
                f'  <geom type="box" size="{box_size/2:.3f} {box_size/2:.3f} {box_size/2:.3f}" rgba="0.75 0.5 0.25 1" '
                f'mass="{box_mass}" priority="1" friction="{box_friction} 0.001 0.001" />\n'
                f'</body>'
            )
        return "\n".join(xml_lines)


def _reachable_cells(start: Coord, rows: int, cols: int, blocked: set[Coord]) -> set[Coord]:
    """BFS sulle celle libere raggiungibili senza attraversare 'blocked'."""
    if start in blocked:
        return set()
    visited = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in blocked and (nr, nc) not in visited:
                visited.add((nr, nc))
                q.append((nr, nc))
    return visited


def _is_connected(rows: int, cols: int, walls: set[Coord]) -> bool:
    free = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in walls]
    if not free:
        return False
    return len(_reachable_cells(free[0], rows, cols, walls)) == len(free)


def generate_instance(
    map_size: int,
    scenario: int,
    num_boxes: int,
    seed: int,
    wall_ratio: float = 0.12,
    reverse_steps: Optional[int] = None,
) -> SokobanInstance:
    """
    Genera un'istanza Sokoban risolubile per costruzione tramite Reverse Play.
    """
    if scenario not in (1, 2, 3):
        raise ValueError("scenario deve essere 1, 2 o 3")
    if scenario == 1:
        num_boxes = 1

    rows = cols = map_size
    rng = random.Random(seed)
    steps = reverse_steps if reverse_steps is not None else max(25, map_size * num_boxes * 5)

    for attempt in range(50):
        # 1. Genera muri mantenendo la connettività globale
        walls: set[Coord] = set()
        all_cells = [(r, c) for r in range(rows) for c in range(cols)]
        rng.shuffle(all_cells)
        max_walls = int(rows * cols * wall_ratio)
        for cell in all_cells:
            if len(walls) >= max_walls:
                break
            walls.add(cell)
            if not _is_connected(rows, cols, walls):
                walls.remove(cell)

        free_cells = [c for c in all_cells if c not in walls]
        if len(free_cells) < num_boxes + 3:
            continue

        # 2. Configura lo stato goal iniziale per il Reverse Play
        if scenario in (1, 3):
            targets = rng.sample(free_cells, num_boxes)
            boxes = list(targets)
            remaining_free = [c for c in free_cells if c not in set(boxes)]
            robot = rng.choice(remaining_free)
            boxes_to_spawn = 0
        else:
            # Scenario 2: 1 target (sink), casse rimosse al goal -> partiamo da 0 casse sul tabellone
            targets = [rng.choice(free_cells)]
            boxes = []
            remaining_free = [c for c in free_cells if c != targets[0]]
            robot = rng.choice(remaining_free)
            boxes_to_spawn = num_boxes

        # 3. Reverse Play: esegue pull inversi (e spawn inversi nello scenario 2)
        for _ in range(steps + boxes_to_spawn * 10):
            blocked = walls | set(boxes)
            reach = _reachable_cells(robot, rows, cols, blocked)

            # In Scenario 2, prima generiamo le casse dal sink
            if boxes_to_spawn > 0:
                tr, tc = targets[0]
                spawn_moves = []
                for dr, dc in DIRS.values():
                    n1 = (tr - dr, tc - dc)       # cella da cui la cassa verrebbe spinta nel sink
                    r_prev = (n1[0] - dr, n1[1] - dc)  # cella da cui il robot spingerebbe
                    if (
                        0 <= n1[0] < rows and 0 <= n1[1] < cols and n1 not in blocked
                        and 0 <= r_prev[0] < rows and 0 <= r_prev[1] < cols and r_prev not in blocked
                        and n1 in reach
                    ):
                        spawn_moves.append((n1, r_prev))
                if spawn_moves:
                    n1, r_prev = rng.choice(spawn_moves)
                    boxes.append(n1)
                    robot = r_prev
                    boxes_to_spawn -= 1
                    continue

            # Cerca possibili pull inversi su tutte le casse presenti
            pull_moves = []
            for idx, (br, bc) in enumerate(boxes):
                for dr, dc in DIRS.values():
                    # Forward push: robot in r_prev -> br, box da br -> (br+dr, bc+dc)
                    # Ma nel reverse pull: la cella dietro (r_pos = br - dr) deve essere libera
                    # e r_prev = r_pos - dr deve essere libera e raggiungibile?
                    # Verifichiamo: se robot e' in r_pos e si muove in r_prev tirando la cassa in r_pos,
                    # in avanti da r_prev spinge la cassa da r_pos a (br, bc)!
                    r_pos = (br - dr, bc - dc)
                    r_prev = (r_pos[0] - dr, r_pos[1] - dc)
                    if (
                        0 <= r_pos[0] < rows and 0 <= r_pos[1] < cols and r_pos not in blocked
                        and 0 <= r_prev[0] < rows and 0 <= r_prev[1] < cols and r_prev not in blocked
                        and r_pos in reach
                    ):
                        pull_moves.append((idx, r_pos, r_prev))

            if pull_moves:
                idx, r_pos, r_prev = rng.choice(pull_moves)
                boxes[idx] = r_pos
                robot = r_prev
            elif reach:
                robot = rng.choice(list(reach))

        # Verifica che nello scenario 2 tutte le casse siano state generate
        # e che negli scenari 1/3 non siano tutte già sui target
        if boxes_to_spawn == 0 and (scenario == 2 or set(boxes) != set(targets)):
            facing = rng.choice(list(DIRS.keys()))
            return SokobanInstance(
                rows=rows,
                cols=cols,
                scenario=scenario,
                seed=seed,
                walls=walls,
                robot=robot,
                facing=facing,
                boxes=boxes,
                targets=targets,
            )

    raise RuntimeError(f"Impossibile generare un'istanza valida dopo 50 tentativi (seed={seed})")


if __name__ == "__main__":
    inst = generate_instance(map_size=5, scenario=3, num_boxes=2, seed=42)
    out_dir = Path("task1_sokoban/ai/generated_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_a.pddl").write_text(inst.to_pddl("A"))
    (out_dir / "test_b.pddl").write_text(inst.to_pddl("B"))
    (out_dir / "layout.json").write_text(json.dumps(inst.to_dict(), indent=2))
    print("Generata istanza 5x5 scenario 3 in", out_dir)
