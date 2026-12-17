"""
Benchmark AI per Task 1 (Sokoban) - Slide 15, punti 3 e 4:
- Confronta Modello A vs Modello B
- Confronta planner ottimale (fast-downward-opt, A* + LM-cut) vs satisficing (fast-downward, LAMA-first)
- Stessi limiti di tempo e memoria per tutte le configurazioni
- Valida ogni piano con PlanValidator
- Salva i risultati in task1_sokoban/results/benchmark_ai.csv
"""

import csv
import io
import re
import tempfile
import time
from pathlib import Path

from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner, PlanValidator, get_environment

from task1_sokoban.ai.generator import generate_instance

get_environment().credits_stream = None

TIME_LIMIT_S = 20.0
MEMORY_LIMIT_MB = 2048  # Documentato per il report (slide 4 & 15)

DOMAIN_FILES = {
    "A": "task1_sokoban/ai/domain_a.pddl",
    "B": "task1_sokoban/ai/domain_b.pddl",
}

PLANNERS = [
    ("optimal", "fast-downward-opt"),
    ("satisficing", "fast-downward"),
]

# Griglia di esperimenti: (map_size, scenario, num_boxes, seeds)
EXPERIMENT_CONFIGS = [
    (5, 1, 1, [1, 2, 3]),
    (5, 2, 2, [1, 2, 3]),
    (5, 3, 2, [1, 2, 3]),
    (10, 1, 1, [1, 2, 3]),
    (10, 2, 2, [1, 2, 3]),
    (10, 2, 3, [1, 2, 3]),
    (10, 3, 2, [1, 2, 3]),
    (10, 3, 3, [1, 2, 3]),
]


def parse_expanded_states(log_text: str) -> int | None:
    """Estrae il numero di stati espansi dal log di Fast Downward."""
    matches = re.findall(r"Expanded\s+(\d+)\s+state\(s\)\.", log_text)
    if matches:
        return int(matches[-1])
    return None


def run_benchmark() -> None:
    out_dir = Path("task1_sokoban/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark_ai.csv"

    reader = PDDLReader()
    rows = []

    with tempfile.TemporaryDirectory() as tmp:
        for map_size, scenario, num_boxes, seeds in EXPERIMENT_CONFIGS:
            for seed in seeds:
                inst = generate_instance(map_size, scenario, num_boxes, seed)

                for model in ("A", "B"):
                    pfile = Path(tmp) / f"p_{map_size}_s{scenario}_b{num_boxes}_seed{seed}_{model}.pddl"
                    pfile.write_text(inst.to_pddl(model))
                    problem = reader.parse_problem(DOMAIN_FILES[model], str(pfile))

                    for mode, planner_name in PLANNERS:
                        log_buf = io.StringIO()
                        t0 = time.perf_counter()
                        try:
                            with OneshotPlanner(name=planner_name) as planner:
                                res = planner.solve(
                                    problem,
                                    timeout=TIME_LIMIT_S,
                                    output_stream=log_buf,
                                )
                            elapsed = time.perf_counter() - t0
                            plan = res.plan
                        except Exception as exc:
                            elapsed = time.perf_counter() - t0
                            plan = None
                            print(f"  [ERR] {exc}")

                        solved = plan is not None
                        plan_cost = len(plan.actions) if solved else None
                        expanded = parse_expanded_states(log_buf.getvalue())

                        valid = False
                        if solved:
                            with PlanValidator(problem_kind=problem.kind) as val:
                                v_res = val.validate(problem, plan)
                                valid = v_res.status.name == "VALID"

                        row = {
                            "map_size": map_size,
                            "scenario": scenario,
                            "num_boxes": num_boxes,
                            "seed": seed,
                            "model": model,
                            "planner_mode": mode,
                            "planner_name": planner_name,
                            "solved": solved,
                            "valid": valid,
                            "plan_cost": plan_cost if plan_cost is not None else "",
                            "run_time_s": round(elapsed, 4),
                            "expanded_states": expanded if expanded is not None else "",
                            "time_limit_s": TIME_LIMIT_S,
                            "memory_limit_mb": MEMORY_LIMIT_MB,
                        }
                        rows.append(row)
                        status_str = f"cost={plan_cost}, exp={expanded}, t={elapsed:.2f}s, valid={valid}" if solved else f"TIMEOUT/UNSOLVED ({elapsed:.2f}s)"
                        print(f"[{map_size}x{map_size} S{scenario} B{num_boxes} seed={seed}] Model {model} | {mode:11s} -> {status_str}")

    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSalvato benchmark completo in: {csv_path} ({len(rows)} righe)")


if __name__ == "__main__":
    run_benchmark()
