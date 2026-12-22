# Intelligent Warehouse Robot Path Planning

A grid-based path-planning project that compares **Ant Colony Optimization
(ACO)** with **A* Search** for a warehouse robot that moves in four directions
and must avoid static obstacles.

The project is implemented in phases so each part can be tested independently.

## Dashboard Preview

![Warehouse Robot Path Planning Dashboard](dashboard.png)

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
