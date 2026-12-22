# Intelligent Warehouse Robot Path Planning

A grid-based path-planning project that compares **Ant Colony Optimization
(ACO)** with **A* Search** for a warehouse robot that moves in four directions
and must avoid static obstacles.

🖥️ Dashboard Preview
dashboard.png

The project is implemented in phases so each part can be tested independently.

## Current implementation

### Phase 1 — Warehouse environment

- Rectangular grid using `(row, column)` coordinates, with `(0, 0)` at top-left.
- Four-direction movement: up, down, left, and right.
- Configurable start, goal, and static obstacles.
- Obstacle addition, removal, clearing, and seeded random generation.
- Valid-neighbour generation, path validation, and ASCII rendering.

### Phase 2 — A* pathfinding

- Finds a minimum-cost route while avoiding obstacles.
- Uses Manhattan distance as the heuristic for four-direction movement.
- Reconstructs and validates the resulting route.
- Reports steps, turns, objective cost, expanded search states, and elapsed time.
- Reports when no route exists.

### Phase 3 — Ant Colony Optimization

- Initializes pheromone on every valid, undirected grid edge.
- Constructs routes using roulette-wheel selection.
- Uses pheromone strength and Manhattan-distance heuristic desirability.
- Prevents an ant from revisiting a cell in its current route.
- Evaporates pheromone after each iteration.
- Deposits more pheromone for lower-cost successful routes.
- Keeps a global best-so-far route and records its cost after every iteration.
- Reports successful ant count, success rate, route quality, and elapsed time.
- Supports a random seed for reproducible experiments.
- Exposes final pheromone levels so the visualizer can display learned trails.

### Phase 4 — Interactive visualizer

- Pygame interface showing the warehouse grid, robot, start, goal, and obstacles.
- Run A* and ACO independently or compare their metrics on the same map.
- Animate the robot along the selected route.
- Add or remove static obstacles with mouse clicks.
- Generate random maps or clear all obstacles.
- Display final ACO pheromone intensity on valid grid edges.

## Shared path objective

Both algorithms are evaluated with the same objective:

```text
J(path) = number_of_steps + turn_penalty * number_of_turns
```

The default `turn_penalty` is `1.0`. A turn is counted whenever the robot
changes movement direction. Obstacles are hard constraints: a valid route may
never enter a blocked cell.

A* stores both the current cell and the direction used to enter it as its
search state. This is necessary because future turning costs depend on the
incoming direction. Its Manhattan heuristic ignores only the non-negative
turn penalty, so it remains an admissible lower bound for the shared cost.

## ACO model used in this project

For a candidate move from cell `i` to neighbouring cell `j`, the probability
of selecting `j` is proportional to:

```text
pheromone(i, j)^alpha * heuristic(j)^beta
```

The heuristic is:

```text
heuristic(j) = 1 / (1 + ManhattanDistance(j, goal))
```

After all ants complete one iteration, pheromone on every valid edge is
reduced by the evaporation rate. Each successful ant deposits:

```text
pheromone_deposit = Q / J(path)
```

on each edge in its route. Thus, lower-cost routes make a larger deposit.
The implementation uses undirected edge pheromone because movement between
neighbouring grid cells is reversible.

### Default ACO parameters

| Parameter | Default | Meaning |
|---|---:|---|
| `ants` | 30 | Number of candidate routes constructed per iteration |
| `iterations` | 100 | Number of pheromone update cycles |
| `alpha` | 1.0 | Influence of pheromone |
| `beta` | 2.0 | Influence of heuristic desirability |
| `evaporation_rate` | 0.3 | Fraction of pheromone evaporated per iteration |
| `initial_pheromone` | 1.0 | Initial pheromone on each valid edge |
| `deposit_constant` | 1.0 | Constant `Q` in the pheromone deposit |
| `turn_penalty` | 1.0 | Cost assigned to each direction change |

These values are initial experimental settings, not universally optimal
parameters. They should be tuned and compared over multiple seeds and maps.

**Important:** ACO is stochastic and does not guarantee an optimal route. If a
run returns no route, that means no ant found one within that run's settings;
it does not, by itself, prove that the warehouse is disconnected. A* provides
the exact optimal baseline for the shared objective on these small grid maps.

## Phase 4 — Interactive visualizer

The Pygame interface lets you:

- View the warehouse grid, start, goal, static obstacles, and current robot position.
- Run A* or ACO independently, or compare both algorithms on the same map.
- Animate the robot along the route selected by the algorithm.
- Click a free grid cell to add an obstacle, or click an obstacle to remove it.
- Generate a new random obstacle layout or clear all obstacles.
- Inspect path steps, turns, objective cost, execution time, expanded A* states, and ACO success rate.
- Toggle the final ACO pheromone field with the `P` key. Stronger learned pheromone edges are drawn more prominently.

The visualizer shows the final learned pheromone field and animates the resulting robot route. It does not animate each ant's individual construction process; that would require recording per-ant trajectories during ACO iterations.

### Visualizer controls

| Control | Action |
|---|---|
| `Run A*` / `1` | Run A* and animate its route |
| `Run ACO` / `2` | Run ACO and animate its best route |
| `Compare` / `C` | Run both, show both metrics, and animate A* |
| `Reset route` / `R` | Clear route and results |
| `SPACE` | Pause or resume robot animation |
| `+` / `-` | Increase or decrease animation speed |
| `P` | Show or hide the final ACO pheromone field |
| Mouse click on grid | Add or remove a static obstacle |
| `ESC` | Exit the visualizer |

## ACO performance optimization

The ACO implementation precomputes the walkable adjacency graph and
Manhattan-distance heuristic weights once per search instead of rebuilding
them for every ant movement. It also:

- Reuses each ant's visited-cell set without copying it for every move.
- Uses a direct weighted-roulette path for the common `alpha=1.0` setting,
  while retaining a log-space fallback for other settings and numerical edge cases.
- Measures each successful route's turn count and objective cost once, then
  reuses that cost for pheromone deposition.
- Validates a newly discovered best route rather than revalidating every
  successful ant route; all ant moves come from the prevalidated adjacency graph.

The transition rule, objective `steps + turn_penalty * turns`, pheromone
evaporation/deposition model, random-seed reproducibility, and result fields are
unchanged. A deterministic comparison against the previous implementation
covered 128 combinations of four maps, four parameter configurations, and
eight seeds; the route, cost history, success counts, and final pheromones
matched in every case.

### Run a repeatable performance benchmark

From the project root:

```bash
python -m benchmarks.benchmark_aco
```

Optional arguments allow changing the number of timed runs, ant count,
iterations, seed, and turn penalty. Compare before/after results on the same
computer and Python version; absolute timings vary by hardware and environment.

## Requirements

- Python 3.10 or newer.
- Algorithms and tests use only the Python standard library.
- The interactive visualizer additionally requires Pygame.

Install the visualizer dependency:

```bash
python -m pip install -r requirements.txt
```

## Run the visualizer

From the project root:

```bash
python -m visualizer.app
```

## Run the console demo

From this directory:

```bash
python demo.py
```

The demo runs A* and ACO on the same sample warehouse and prints both routes
and their metrics. The ACO demo uses a fixed seed (`42`) so its route is
reproducible with the same Python implementation and project version.

## Run all tests

```bash
python -m unittest discover -s tests -v
```

## Use the algorithms in your own script

```python
from algorithms import ACOConfig, aco_search, astar_search
from environment import Warehouse

warehouse = Warehouse(
    rows=10,
    cols=14,
    start=(1, 1),
    goal=(8, 12),
    obstacles={(2, 3), (3, 3), (4, 3)},
)

# Exact baseline for the shared objective.
astar_result = astar_search(warehouse, turn_penalty=1.0)

# Stochastic ACO search. A seed makes this run reproducible.
aco_config = ACOConfig(ants=30, iterations=100, turn_penalty=1.0)
aco_result = aco_search(warehouse, aco_config, seed=42)

for name, result in (("A*", astar_result), ("ACO", aco_result)):
    if result.found:
        print(name, "route:", result.path)
        print(name, "steps / turns / cost:", result.steps, result.turns, result.cost)
        print(warehouse.render(result.path))
    else:
        print(name, "did not find a route")
```

## Project structure

```text
warehouse_path_planning/
├── algorithms/
│   ├── __init__.py
│   ├── aco.py
│   ├── ant.py
│   ├── astar.py
│   └── path_metrics.py
├── environment/
│   ├── __init__.py
│   ├── grid.py
│   ├── obstacles.py
│   └── warehouse.py
├── visualizer/
│   ├── __init__.py
│   ├── app.py
│   └── geometry.py
├── benchmarks/
│   ├── __init__.py
│   └── benchmark_aco.py
├── tests/
│   ├── test_aco.py
│   ├── test_astar.py
│   ├── test_visualizer_geometry.py
│   └── test_warehouse.py
├── demo.py
├── requirements.txt
└── README.md
```

## Next phase

Add an experiment runner that evaluates A* and ACO over multiple obstacle layouts
and random seeds, then produces comparison tables and charts for path cost,
turn count, runtime, ACO success rate, and optimality gap.
