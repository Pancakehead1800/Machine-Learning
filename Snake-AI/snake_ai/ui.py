"""ALGORY-inspired Pygame view. Drawing never changes game coordinates or rules."""
import pygame

BG = "#0A0507"
SURFACE = "#0F0A0D"
GRID = "#141015"
BORDER = "#2A1319"
RED = "#FF3B5C"
TEXT = "#F5F5F7"
SECONDARY = "#A3A3AA"


class GameView:
    def __init__(self, width, height, block_size):
        pygame.display.init()
        pygame.font.init()
        self.scale = 2
        self.cell = block_size * self.scale
        self.board = pygame.Rect(24, 80, width * self.scale, height * self.scale)
        self.display = pygame.display.set_mode((max(688, self.board.right + 24), self.board.bottom + 112))
        pygame.display.set_caption("Snake AI | Learning Lab")
        self.label_font = pygame.font.SysFont("consolas", 15)
        self.title_font = pygame.font.SysFont("segoeui", 24, bold=True)
        self.number_font = pygame.font.SysFont("consolas", 25, bold=True)

    def text(self, value, position, font=None, color=TEXT):
        self.display.blit((font or self.label_font).render(str(value), True, color), position)

    def draw(self, game, fast=False):
        self.display.fill(BG)
        self.text("SNAKE / AI", (24, 20), self.title_font)
        self.text("LEARNING LAB", (24, 52), color=SECONDARY)
        self.text("FAST / VIEW FROZEN" if fast else "TRAINING / 20 FPS",
                  (self.display.get_width() - 208, 32), color=RED)
        pygame.draw.rect(self.display, SURFACE, self.board)
        for x in range(self.board.left, self.board.right, self.cell):
            pygame.draw.line(self.display, GRID, (x, self.board.top), (x, self.board.bottom))
        for y in range(self.board.top, self.board.bottom, self.cell):
            pygame.draw.line(self.display, GRID, (self.board.left, y), (self.board.right, y))
        pygame.draw.rect(self.display, BORDER, self.board, 1)
        for index, point in enumerate(game.snake):
            rect = pygame.Rect(self.board.x + point.x * self.scale + 3,
                               self.board.y + point.y * self.scale + 3,
                               self.cell - 6, self.cell - 6)
            pygame.draw.rect(self.display, TEXT if index == 0 else SECONDARY, rect, border_radius=4)
            if index == 0:
                pygame.draw.rect(self.display, RED, rect, 2, border_radius=4)
        if game.food is not None:
            center = (self.board.x + game.food.x * self.scale + self.cell // 2,
                      self.board.y + game.food.y * self.scale + self.cell // 2)
            pygame.draw.circle(self.display, RED, center, self.cell // 5)
        y = self.board.bottom + 16
        metrics = (("SCORE", game.score), ("BEST", game.record),
                   ("GAMES", game.games), ("MEAN", f"{game.mean_score:.2f}"))
        spacing = (self.display.get_width() - 48) // 4
        for index, (label, value) in enumerate(metrics):
            x = 24 + index * spacing
            self.text(label, (x, y), color=SECONDARY)
            self.text(value, (x, y + 20), self.number_font)
        self.text("SPACE  watch / fast     ESC  quit", (24, y + 68), color=SECONDARY)
        pygame.display.flip()
