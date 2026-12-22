"""Interactive warehouse path-planning visualizer built with Pygame.

Run from the project root with: python -m visualizer.app
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from typing import Callable

try:
    import pygame
except ImportError as exc:  # pragma: no cover - environment dependent
    raise SystemExit(
        "Pygame is required for the visualizer. Install it with:\n"
        "    python -m pip install -r requirements.txt"
    ) from exc

from algorithms import ACOConfig, ACOResult, AStarResult, aco_search, astar_search
from environment import Warehouse
from environment.grid import Position
from .geometry import pixel_to_cell


# ------------------------------ Appearance ---------------------------------

WINDOW_BG = (17, 24, 39)
PANEL_BG = (25, 35, 52)
CELL_FREE = (235, 241, 247)
CELL_BORDER = (205, 215, 226)
OBSTACLE = (54, 66, 82)
START = (45, 160, 105)
GOAL = (221, 91, 91)
ROUTE = (87, 184, 220)
ROBOT = (33, 102, 190)
TEXT = (232, 239, 247)
MUTED = (157, 174, 194)
BUTTON = (49, 67, 91)
BUTTON_HOVER = (65, 88, 118)
BUTTON_DISABLED = (48, 55, 67)
ACCENT = (96, 165, 250)
SUCCESS = (77, 190, 135)
WARNING = (242, 178, 76)

CELL_SIZE = 42
GRID_LEFT = 28
GRID_TOP = 92
PANEL_WIDTH = 300
PANEL_GAP = 28
WINDOW_MARGIN = 28


@dataclass
class Button:
    """Small clickable button definition."""

    label: str
    rect: pygame.Rect
    callback: Callable[[], None]
    enabled: bool = True

    def draw(self, surface: pygame.Surface, font: pygame.font.Font, mouse: tuple[int, int]) -> None:
        hovered = self.rect.collidepoint(mouse) and self.enabled
        if not self.enabled:
            color = BUTTON_DISABLED
        else:
            color = BUTTON_HOVER if hovered else BUTTON
        pygame.draw.rect(surface, color, self.rect, border_radius=8)
        pygame.draw.rect(surface, (83, 103, 129), self.rect, width=1, border_radius=8)
        label_surface = font.render(self.label, True, TEXT if self.enabled else MUTED)
        surface.blit(label_surface, label_surface.get_rect(center=self.rect.center))


class WarehouseVisualizer:
    """Pygame application for editing and exploring warehouse routes."""

    def __init__(self, warehouse: Warehouse | None = None) -> None:
        pygame.init()
        pygame.display.set_caption("Warehouse Robot Path Planning | A* vs ACO")

        self.warehouse = warehouse or self._sample_warehouse()
        self.turn_penalty = 1.0
        self.aco_config = ACOConfig(
            ants=30,
            iterations=100,
            alpha=1.0,
            beta=2.0,
            evaporation_rate=0.3,
            initial_pheromone=1.0,
            deposit_constant=1.0,
            turn_penalty=self.turn_penalty,
        )

        self.grid_width = self.warehouse.cols * CELL_SIZE
        self.grid_height = self.warehouse.rows * CELL_SIZE
        self.panel_left = GRID_LEFT + self.grid_width + PANEL_GAP
        self.window_width = self.panel_left + PANEL_WIDTH + WINDOW_MARGIN
        self.window_height = max(760, GRID_TOP + self.grid_height + 150)
        self.screen = pygame.display.set_mode((self.window_width, self.window_height))
        self.clock = pygame.time.Clock()

        self.small_font = pygame.font.SysFont("arial", 14)
        self.tiny_font = pygame.font.SysFont("arial", 12)
        self.title_font = pygame.font.SysFont("arial", 25, bold=True)
        self.heading_font = pygame.font.SysFont("arial", 17, bold=True)

        self.astar_result: AStarResult | None = None
        self.aco_result: ACOResult | None = None
        self.active_algorithm: str | None = None
        self.active_path: tuple[Position, ...] | None = None
        self.robot_index = 0
        self.animation_accumulator = 0.0
        self.animation_delay = 0.14
        self.paused = False
        self.show_pheromones = True
        self.status = "Choose A* or ACO to find a route."
        self.status_color = MUTED
        self.buttons = self._build_buttons()
        self.running = True

    @staticmethod
    def _sample_warehouse() -> Warehouse:
        return Warehouse(
            rows=10,
            cols=14,
            start=(1, 1),
            goal=(8, 12),
            obstacles={
                (2, 3), (3, 3), (4, 3), (5, 3),
                (5, 4), (5, 5), (5, 6), (5, 7),
                (2, 8), (3, 8), (4, 8),
                (7, 9), (7, 10), (7, 11),
            },
        )

    def _build_buttons(self) -> list[Button]:
        x = self.panel_left
        width = PANEL_WIDTH
        gap = 9
        half = (width - gap) // 2
        y = 154
        height = 38
        buttons = [
            Button("Run A*", pygame.Rect(x, y, half, height), self.run_astar),
            Button("Run ACO", pygame.Rect(x + half + gap, y, half, height), self.run_aco),
            Button("Compare", pygame.Rect(x, y + height + gap, width, height), self.compare),
            Button("Reset route", pygame.Rect(x, y + 2 * (height + gap), half, height), self.reset_route),
            Button("Clear obstacles", pygame.Rect(x + half + gap, y + 2 * (height + gap), half, height), self.clear_obstacles),
            Button("Random map", pygame.Rect(x, y + 3 * (height + gap), width, height), self.random_map),
        ]
        return buttons

    def _set_route(self, algorithm: str, path: tuple[Position, ...] | None) -> None:
        self.active_algorithm = algorithm
        self.active_path = path
        self.robot_index = 0
        self.animation_accumulator = 0.0
        self.paused = False

    def run_astar(self) -> None:
        self.astar_result = astar_search(self.warehouse, turn_penalty=self.turn_penalty)
        self._set_route("A*", self.astar_result.path)
        if self.astar_result.found:
            self.status = f"A* found a route with cost {self.astar_result.cost:.1f}. Robot animation started."
            self.status_color = SUCCESS
        else:
            self.status = "A* could not find a route. Edit the obstacles or generate another map."
            self.status_color = WARNING

    def run_aco(self) -> None:
        self.aco_result = aco_search(self.warehouse, self.aco_config, seed=42)
        self._set_route("ACO", self.aco_result.path)
        if self.aco_result.found:
            self.status = f"ACO found a route with cost {self.aco_result.cost:.1f}. Learned pheromone trails are shown."
            self.status_color = SUCCESS
        else:
            self.status = "No ant found a complete route in this ACO run. Try again or edit the map."
            self.status_color = WARNING

    def compare(self) -> None:
        self.astar_result = astar_search(self.warehouse, turn_penalty=self.turn_penalty)
        self.aco_result = aco_search(self.warehouse, self.aco_config, seed=42)
        # Animate the exact A* baseline; both sets of metrics remain visible.
        self._set_route("A*", self.astar_result.path)
        if self.astar_result.found and self.aco_result.found:
            gap = (self.aco_result.cost - self.astar_result.cost) / self.astar_result.cost * 100
            self.status = f"Compared both algorithms. ACO optimality gap: {gap:.1f}%. Animating A* route."
            self.status_color = SUCCESS
        elif self.astar_result.found:
            self.status = "A* found a route, but no ACO ant found one in this run. Animating A*."
            self.status_color = WARNING
        else:
            self.status = "No route found by A*. The map may be disconnected."
            self.status_color = WARNING

    def reset_route(self) -> None:
        self.astar_result = None
        self.aco_result = None
        self.active_algorithm = None
        self.active_path = None
        self.robot_index = 0
        self.animation_accumulator = 0.0
        self.paused = False
        self.status = "Route cleared. Choose A* or ACO to search again."
        self.status_color = MUTED

    def clear_obstacles(self) -> None:
        self.warehouse.clear_obstacles()
        self.reset_route()
        self.status = "All obstacles cleared. Run an algorithm to find a route."

    def random_map(self) -> None:
        rng = random.Random()
        obstacle_count = max(1, int(self.warehouse.rows * self.warehouse.cols * 0.18))
        # Generate a seeded-by-entropy map and prefer one that A* can solve.
        route_exists = False
        for _ in range(40):
            self.warehouse.set_random_obstacles(obstacle_count, seed=rng.randrange(1_000_000_000))
            if astar_search(self.warehouse, self.turn_penalty).found:
                route_exists = True
                break
        self.reset_route()
        if route_exists:
            self.status = f"Generated a new map with {len(self.warehouse.obstacles)} obstacles and a valid route."
            self.status_color = SUCCESS
        else:
            self.status = "Generated a map, but no route was confirmed. Clear or edit obstacles."
            self.status_color = WARNING

    def toggle_obstacle_at(self, mouse_position: tuple[int, int]) -> None:
        cell = pixel_to_cell(
            *mouse_position,
            grid_left=GRID_LEFT,
            grid_top=GRID_TOP,
            cell_size=CELL_SIZE,
            rows=self.warehouse.rows,
            cols=self.warehouse.cols,
        )
        if cell is None or cell in (self.warehouse.start, self.warehouse.goal):
            return
        if cell in self.warehouse.obstacles:
            self.warehouse.remove_obstacle(cell)
        else:
            self.warehouse.add_obstacle(cell)
        self.reset_route()
        self.status = f"Warehouse edited at {cell}. Run an algorithm to update the route."

    def _handle_key(self, key: int) -> None:
        if key == pygame.K_1:
            self.run_astar()
        elif key == pygame.K_2:
            self.run_aco()
        elif key == pygame.K_c:
            self.compare()
        elif key == pygame.K_r:
            self.reset_route()
        elif key == pygame.K_SPACE:
            if self.active_path:
                self.paused = not self.paused
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.animation_delay = max(0.03, self.animation_delay * 0.8)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.animation_delay = min(1.0, self.animation_delay * 1.25)
        elif key == pygame.K_p:
            self.show_pheromones = not self.show_pheromones

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                else:
                    self._handle_key(event.key)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                clicked_button = False
                for button in self.buttons:
                    if button.enabled and button.rect.collidepoint(event.pos):
                        button.callback()
                        clicked_button = True
                        break
                if not clicked_button:
                    self.toggle_obstacle_at(event.pos)

    def _update(self, delta_seconds: float) -> None:
        if not self.active_path or self.paused or self.robot_index >= len(self.active_path) - 1:
            return
        self.animation_accumulator += delta_seconds
        while self.animation_accumulator >= self.animation_delay:
            self.animation_accumulator -= self.animation_delay
            if self.robot_index < len(self.active_path) - 1:
                self.robot_index += 1
            else:
                break

    @staticmethod
    def _cell_rect(row: int, col: int) -> pygame.Rect:
        return pygame.Rect(
            GRID_LEFT + col * CELL_SIZE + 2,
            GRID_TOP + row * CELL_SIZE + 2,
            CELL_SIZE - 4,
            CELL_SIZE - 4,
        )

    def _draw_warehouse(self) -> None:
        pygame.draw.rect(
            self.screen,
            (211, 222, 233),
            pygame.Rect(GRID_LEFT - 3, GRID_TOP - 3, self.grid_width + 6, self.grid_height + 6),
            border_radius=8,
        )
        for row in range(self.warehouse.rows):
            for col in range(self.warehouse.cols):
                cell = (row, col)
                rect = self._cell_rect(row, col)
                if cell == self.warehouse.start:
                    fill = START
                elif cell == self.warehouse.goal:
                    fill = GOAL
                elif cell in self.warehouse.obstacles:
                    fill = OBSTACLE
                else:
                    fill = CELL_FREE
                pygame.draw.rect(self.screen, fill, rect, border_radius=4)

        # Show learned pheromone intensity on grid edges after an ACO run.
        if self.show_pheromones and self.aco_result:
            self._draw_pheromones(self.aco_result)

        # Draw the selected path as a connecting line and highlighted cells.
        if self.active_path:
            centers = [self._cell_center(cell) for cell in self.active_path]
            if len(centers) > 1:
                pygame.draw.lines(self.screen, ROUTE, False, centers, width=7)
            for cell in self.active_path[1:-1]:
                pygame.draw.circle(self.screen, ROUTE, self._cell_center(cell), 7)

        # Draw grid borders on top of route overlays.
        for row in range(self.warehouse.rows):
            for col in range(self.warehouse.cols):
                pygame.draw.rect(self.screen, CELL_BORDER, self._cell_rect(row, col), width=1, border_radius=4)

        self._draw_endpoint_label(self.warehouse.start, "S")
        self._draw_endpoint_label(self.warehouse.goal, "G")

        if self.active_path:
            robot_cell = self.active_path[self.robot_index]
            center = self._cell_center(robot_cell)
            pygame.draw.circle(self.screen, (255, 255, 255), center, 13)
            pygame.draw.circle(self.screen, ROBOT, center, 10)
            pygame.draw.circle(self.screen, (255, 255, 255), center, 3)

    def _cell_center(self, cell: Position) -> tuple[int, int]:
        row, col = cell
        return (
            GRID_LEFT + col * CELL_SIZE + CELL_SIZE // 2,
            GRID_TOP + row * CELL_SIZE + CELL_SIZE // 2,
        )

    def _draw_endpoint_label(self, cell: Position, label: str) -> None:
        center = self._cell_center(cell)
        surface = self.small_font.render(label, True, (255, 255, 255))
        self.screen.blit(surface, surface.get_rect(center=center))

    def _draw_pheromones(self, result: ACOResult) -> None:
        levels = result.pheromone_levels
        if not levels:
            return
        values = [value for _first, _second, value in levels]
        low, high = min(values), max(values)
        spread = high - low
        for first, second, value in levels:
            if spread <= 1e-12:
                intensity = 0.0
            else:
                intensity = (value - low) / spread
            # Logically encode stronger learned trails with thicker amber lines.
            color = (
                int(116 + 124 * intensity),
                int(107 + 65 * intensity),
                int(180 - 130 * intensity),
            )
            width = 1 + int(round(4 * intensity))
            pygame.draw.line(
                self.screen,
                color,
                self._cell_center(first),
                self._cell_center(second),
                width=max(1, width),
            )

    def _draw_header(self) -> None:
        title = self.title_font.render("Warehouse Robot Path Planning", True, TEXT)
        subtitle = self.small_font.render("A* Search  |  Ant Colony Optimization", True, MUTED)
        self.screen.blit(title, (GRID_LEFT, 24))
        self.screen.blit(subtitle, (GRID_LEFT + 1, 58))

    def _draw_text(self, text: str, x: int, y: int, color: tuple[int, int, int] = TEXT, font: pygame.font.Font | None = None) -> int:
        chosen_font = font or self.small_font
        surface = chosen_font.render(text, True, color)
        self.screen.blit(surface, (x, y))
        return surface.get_height()

    def _draw_wrapped(self, text: str, x: int, y: int, width: int, color: tuple[int, int, int] = MUTED) -> int:
        words = text.split()
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if self.small_font.size(candidate)[0] <= width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        for line in lines:
            self._draw_text(line, x, y, color)
            y += 19
        return y

    def _draw_compact_result(self, title: str, result: AStarResult | ACOResult | None, y: int) -> int:
        """Draw one algorithm's metrics compactly in the sidebar."""
        self._draw_text(title, self.panel_left, y, ACCENT, self.heading_font)
        y += 23
        if result is None:
            self._draw_text("Not run yet", self.panel_left, y, MUTED)
            return y + 25
        if not result.found:
            self._draw_text("No route found", self.panel_left, y, WARNING)
            return y + 25

        left_x = self.panel_left
        right_x = self.panel_left + 151
        pairs = [
            (f"Steps: {result.steps}", f"Turns: {result.turns}"),
            (f"Cost: {result.cost:.2f}", f"Time: {result.elapsed_seconds * 1000:.2f} ms"),
        ]
        for left_value, right_value in pairs:
            self._draw_text(left_value, left_x, y, TEXT, self.tiny_font)
            self._draw_text(right_value, right_x, y, TEXT, self.tiny_font)
            y += 20
        if isinstance(result, AStarResult):
            self._draw_text(f"Expanded states: {result.expanded_nodes}", left_x, y, MUTED, self.tiny_font)
            y += 20
        else:
            self._draw_text(f"Ant success: {result.success_rate:.1%}", left_x, y, MUTED, self.tiny_font)
            self._draw_text(f"Iterations: {result.iterations_completed}", right_x, y, MUTED, self.tiny_font)
            y += 20
        return y + 4

    def _draw_panel(self) -> None:
        panel_rect = pygame.Rect(self.panel_left - 15, 24, PANEL_WIDTH + 30, self.window_height - 24)
        pygame.draw.rect(self.screen, PANEL_BG, panel_rect, border_radius=14)
        self._draw_text("CONTROLS", self.panel_left, 38, TEXT, self.heading_font)
        for button in self.buttons:
            button.draw(self.screen, self.small_font, pygame.mouse.get_pos())

        self._draw_text("EDIT WAREHOUSE", self.panel_left, 355, TEXT, self.heading_font)
        self._draw_wrapped(
            "Click a free cell to add an obstacle, or click an obstacle to remove it. Start and goal stay fixed.",
            self.panel_left,
            380,
            PANEL_WIDTH,
        )
        self._draw_text("RESULTS", self.panel_left, 451, TEXT, self.heading_font)
        y = 478
        y = self._draw_compact_result("A* Search", self.astar_result, y)
        y = self._draw_compact_result("ACO", self.aco_result, y)

        # Status is kept in a separate footer at the bottom of the sidebar.
        footer_y = self.window_height - 80
        pygame.draw.rect(
            self.screen,
            (32, 46, 65),
            pygame.Rect(self.panel_left, footer_y - 8, PANEL_WIDTH, 64),
            border_radius=8,
        )
        self._draw_text("STATUS", self.panel_left + 10, footer_y, MUTED, self.tiny_font)
        self._draw_wrapped(self.status, self.panel_left + 10, footer_y + 17, PANEL_WIDTH - 20, self.status_color)

    def _draw_legend(self) -> None:
        y = GRID_TOP + self.grid_height + 17
        items = [
            (START, "Start"),
            (GOAL, "Goal"),
            (OBSTACLE, "Obstacle"),
            (ROUTE, "Route"),
            (ROBOT, "Robot"),
        ]
        x = GRID_LEFT
        for color, label in items:
            pygame.draw.rect(self.screen, color, pygame.Rect(x, y + 2, 13, 13), border_radius=3)
            self._draw_text(label, x + 19, y, MUTED, self.tiny_font)
            x += 90 if label != "Obstacle" else 105
        if self.show_pheromones and self.aco_result:
            self._draw_text("P = pheromone intensity", GRID_LEFT, y + 24, (221, 174, 96), self.tiny_font)

    def _draw_shortcuts(self) -> None:
        shortcuts = "Keys: 1 = A*   2 = ACO   C = Compare   SPACE = Pause   +/- = Speed   P = Pheromone   ESC = Quit"
        text = self.tiny_font.render(shortcuts, True, MUTED)
        x = max(GRID_LEFT, (self.window_width - text.get_width()) // 2)
        y = self.window_height - 22
        self.screen.blit(text, (x, y))

    def draw(self) -> None:
        self.screen.fill(WINDOW_BG)
        self._draw_header()
        self._draw_warehouse()
        self._draw_legend()
        self._draw_panel()
        self._draw_shortcuts()
        pygame.display.flip()

    def run(self) -> None:
        while self.running:
            delta_seconds = self.clock.tick(60) / 1000.0
            self._handle_events()
            self._update(delta_seconds)
            self.draw()
        pygame.quit()


def main() -> None:
    try:
        WarehouseVisualizer().run()
    except KeyboardInterrupt:
        pygame.quit()
        sys.exit(130)


if __name__ == "__main__":
    main()
