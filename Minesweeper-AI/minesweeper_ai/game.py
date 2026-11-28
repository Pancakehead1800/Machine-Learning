"""Reveal-only game, adapted from game2.py; AI belongs in agent.py."""

import random

import numpy as np
import pygame


BACKGROUND = "#0A0507"
SURFACE = "#0F0A0D"
SURFACE_ALT = "#141015"
BORDER = "#2A1319"
ACTIVE_BORDER = "#7A1825"
RED = "#FF3B5C"
TEXT = "#F5F5F7"
SECONDARY = "#A3A3AA"
SUCCESS = "#39D98A"

UNKNOWN = -1
MINE = 10
SPEED = 2
TILE_SIZE = 40
NUM_MINES = 10
PADDING = 16
HEADER_HEIGHT = 88
FOOTER_HEIGHT = 56


class MinesweeperAI:
    """Existing environment API; despite its historical name, this is no AI.

    Coordinates are (x, y), board indexing is [y][x]. play_step returns
    -1 for a loss, 0 while playing, and 1 for a win. step adds observation
    and reward. Hidden mine positions are environment internals.
    """

    def __init__(self, w=9, h=9):
        # Guarantee every first click has room for ten mines outside its 3x3.
        if not isinstance(w, int) or not isinstance(h, int) or w <= 0 or h <= 0:
            raise ValueError("Board dimensions must be positive integers.")
        if w * h - min(w, 3) * min(h, 3) < NUM_MINES:
            raise ValueError("Board is too small for ten mines and a safe opening.")
        pygame.init()
        self.w = w
        self.h = h
        self.display = pygame.display.set_mode((max(392, w * TILE_SIZE + 2 * PADDING),
                                                h * TILE_SIZE + HEADER_HEIGHT + FOOTER_HEIGHT))
        pygame.display.set_caption("Minesweeper | ALGORY")
        self.font = pygame.font.SysFont("consolas", 24, bold=True)
        self.label_font = pygame.font.SysFont("consolas", 14)
        self.clock = pygame.time.Clock()
        self.render = True
        self.focus = (0, 0)
        self.status = 0
        self.reset()

    def reset(self):
        self.board = [[-1 for _ in range(self.w)] for _ in range(self.h)]
        self.mines = set()
        self.clicks = 0
        self.hidden_space = self.w * self.h - NUM_MINES
        self.status = 0
        self._update_ui()
        # 10 is mine
        # -1 is unknown
        # 0 is clear
        # 1-8 is number of mines

    def play_step(self, pt):
        """Reveal an available cell and return -1 (loss), 0, or 1 (win)."""
        x, y = pt
        if self.status:
            raise ValueError("Reset the finished game before taking another action.")
        if not (0 <= x < self.w and 0 <= y < self.h) or self.board[y][x] != UNKNOWN:
            raise ValueError("Choose a covered cell inside the board.")
        self.focus = pt
        if self.clicks == 0:
            self._load_mines(pt, NUM_MINES)
        self.clicks += 1

        # 1: Check events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.render = not self.render

        # 2: Perform action
        self._check_point(pt)

        # 3: Check if game over
        done = 0
        if self.board[y][x] == 10:
            done = -1
        elif self.hidden_space == 0:
            done = 1
        self.status = done

        # 4: Update UI
        if self.render:
            self._update_ui()
            self.clock.tick(SPEED)
        else:
            pygame.event.pump()

        # Terminal status is a signed integer, not a boolean done mask.
        return done

    def _check_point(self, pt):
        x, y = pt
        if pt in self.mines:
            self.board[y][x] = 10
        else:
            def count_mines(pt):
                x, y = pt
                res = 0
                for dx, dy in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]:
                    if (x + dx, y + dy) in self.mines:
                        res += 1
                return res

            visited = set()
            queue = []
            queue.append(pt)

            while queue:
                cur = queue.pop(0)
                x, y = cur
                if cur in visited or self.board[y][x] != -1:
                    continue
                visited.add(cur)
                self.board[y][x] = count_mines(cur)
                self.hidden_space -= 1
                if self.board[y][x] == 0:
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]:
                        if 0 <= x + dx < self.w and 0 <= y + dy < self.h:
                            queue.append((x + dx, y + dy))

    def _load_mines(self, start_point, num_mines):
        while len(self.mines) < num_mines:
            x = random.randint(0, self.w - 1)
            y = random.randint(0, self.h - 1)
            # need to have start_point clear at the start, so no mines there are around it
            if abs(x - start_point[0]) <= 1 and abs(y - start_point[1]) <= 1:
                continue
            if (x, y) not in self.mines:
                self.mines.add((x, y))

    def _update_ui(self):
        self.display.fill(BACKGROUND)
        title = self.font.render("MINESWEEPER", True, TEXT)
        self.display.blit(title, (PADDING, 12))
        summary = f"{self.w} x {self.h}   /   {NUM_MINES} MINES   /   {self.clicks} MOVES"
        self.display.blit(self.label_font.render(summary, True, SECONDARY), (PADDING, 44))
        pygame.draw.line(self.display, ACTIVE_BORDER, (PADDING, 72),
                         (self.display.get_width() - PADDING, 72))
        for y in range(self.h):
            for x in range(self.w):
                value = self.board[y][x]
                rect = pygame.Rect(PADDING + x * TILE_SIZE, HEADER_HEIGHT + y * TILE_SIZE,
                                   TILE_SIZE - 2, TILE_SIZE - 2)
                pygame.draw.rect(self.display, SURFACE_ALT if value == UNKNOWN else SURFACE,
                                 rect, border_radius=4)
                pygame.draw.rect(self.display, SECONDARY if value == UNKNOWN else BORDER,
                                 rect, width=1, border_radius=4)
                label = "X" if value == MINE else (str(value) if value > 0 else "")
                if label:
                    text = self.font.render(label, True, RED if value == MINE else TEXT)
                    self.display.blit(text, text.get_rect(center=rect.center))
                if (x, y) == self.focus:
                    pygame.draw.rect(self.display, RED, rect, width=2, border_radius=4)
        footer_y = HEADER_HEIGHT + self.h * TILE_SIZE + 8
        status = {-1: "MINE HIT / R TO RESTART", 0: f"{self.hidden_space} SAFE CELLS LEFT",
                  1: "BOARD CLEARED / R TO RESTART"}[self.status]
        color = RED if self.status == -1 else SUCCESS if self.status == 1 else TEXT
        self.display.blit(self.label_font.render(status, True, color), (PADDING, footer_y))
        hint = "CLICK / ARROWS + ENTER   R RESET   ESC EXIT"
        self.display.blit(self.label_font.render(hint, True, SECONDARY), (PADDING, footer_y + 22))
        pygame.display.flip()

    def get_observation(self):
        numbers = np.zeros((self.h, self.w), dtype=np.float32)
        unknown_mask = np.ones((self.h, self.w), dtype=np.float32)
        for y in range(self.h):
            for x in range(self.w):
                v = self.board[y][x]
                if v == -1:
                    numbers[y, x] = 0.0
                    unknown_mask[y, x] = 1.0
                elif v == 10:
                    numbers[y, x] = 1.0
                    unknown_mask[y, x] = 0.0
                else:
                    numbers[y, x] = v / 8.0
                    unknown_mask[y, x] = 0.0
        obs = np.stack([numbers, unknown_mask], axis=0)
        return obs

    def available_actions(self):
        actions = []
        for y in range(self.h):
            for x in range(self.w):
                if self.board[y][x] == -1:
                    actions.append((x, y))
        return actions

    def step(self, pt):
        done = self.play_step(pt)
        if self.board[pt[1]][pt[0]] == 10:
            reward = -1.0
        else:
            reward = 0.05
            if self.hidden_space == 0:
                reward = 1.0
        obs = self.get_observation()
        return obs, reward, done


def main():
    """Play manually; mouse and keyboard share the existing reveal operation."""
    game = MinesweeperAI()
    running = True
    try:
        while running:
            for event in pygame.event.get():
                point = None
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        game.reset()
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        point = game.focus
                    else:
                        dx, dy = {pygame.K_LEFT: (-1, 0), pygame.K_RIGHT: (1, 0),
                                  pygame.K_UP: (0, -1), pygame.K_DOWN: (0, 1)}.get(event.key, (0, 0))
                        x, y = game.focus
                        game.focus = (max(0, min(game.w - 1, x + dx)),
                                      max(0, min(game.h - 1, y + dy)))
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    px, py = event.pos
                    point = ((px - PADDING) // TILE_SIZE, (py - HEADER_HEIGHT) // TILE_SIZE)
                if running and point is not None and not game.status:
                    x, y = point
                    if 0 <= x < game.w and 0 <= y < game.h and game.board[y][x] == UNKNOWN:
                        game.play_step(point)
            game._update_ui()
            game.clock.tick(60)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
