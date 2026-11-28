import pygame
import random
from enum import Enum
from collections import namedtuple, deque
import numpy as np
from .ui import GameView

class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4

Point = namedtuple('Point', 'x, y')

BLOCK_SIZE = 20
SPEED = 20

class SnakeGameAI:

    def __init__(self, w=320, h=240, headless=False):
        if w < 6 * BLOCK_SIZE or h < 3 * BLOCK_SIZE or w % BLOCK_SIZE or h % BLOCK_SIZE:
            raise ValueError("Board dimensions must be multiples of 20, at least 120 by 60.")
        self.w = w
        self.h = h
        self.headless = headless
        self.view = None if headless else GameView(w, h, BLOCK_SIZE)
        self.clock = pygame.time.Clock()
        self.render = True
        self.games = 0
        self.record = 0
        self.mean_score = 0
        self.past_states = deque(maxlen=100)
        self.reset()


    def reset(self):
        # init game state
        self.direction = Direction.RIGHT

        self.head = Point((self.w // BLOCK_SIZE // 2) * BLOCK_SIZE,
                          (self.h // BLOCK_SIZE // 2) * BLOCK_SIZE)
        self.snake = [self.head,
                      Point(self.head.x-BLOCK_SIZE, self.head.y),
                      Point(self.head.x-(2*BLOCK_SIZE), self.head.y)]

        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0
        self.past_states.clear()


    def _place_food(self):
        occupied = set(self.snake)
        empty = [Point(x, y) for x in range(0, self.w, BLOCK_SIZE)
                 for y in range(0, self.h, BLOCK_SIZE) if Point(x, y) not in occupied]
        self.food = random.choice(empty) if empty else None

    def reachable_space(self, start_point = None):
        if start_point is None:
            start_point = self.head

        if self.is_collision(start_point):
            return 0
        
        visited = set()
        queue = deque([start_point])
        res = 0

        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue

            visited.add(cur)
            res += 1

            for dx, dy in [(20, 0), (-20, 0), (0, 20), (0, -20)]:
                next_point = Point(cur.x + dx, cur.y + dy)
                if not self.is_collision(next_point) and next_point not in visited:
                    queue.append(next_point)

        return res


    def play_step(self, action):
        self.frame_iteration += 1
        # 1. collect user input
        for event in ([] if self.headless else pygame.event.get()):
            if event.type == pygame.QUIT:
                raise SystemExit
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    raise SystemExit
                if event.key == pygame.K_SPACE:
                    self.render = not self.render
                    self.view.draw(self, fast=not self.render)

        space_before = self.reachable_space()
        
        # 2. move
        self._move(action) # update the head
        self.snake.insert(0, self.head)

        space_after = self.reachable_space()
        
        # 3. check if game over
        reward = 0
        game_over = False
        if self.is_collision() or self.frame_iteration > 100*len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score

        # 4. place new food or just move
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
            if self.food is None:
                if self.view:
                    self.view.draw(self)
                return reward, True, self.score
        else:
            self.snake.pop()

        # 5. check if looping or trapping
        state = (self.head, tuple(self.snake), self.food)
        if state in self.past_states:
            reward = -1
        else:
            self.past_states.append(state)
        if space_after + 2 < space_before:
            reward = -1
        
        # 6. update ui and clock
        if self.render and self.view:
            self._update_ui()
            self.clock.tick(SPEED)
            
        # 7. return game over and score
        return reward, game_over, self.score


    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        # hits boundary
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
        # hits itself
        if pt in self.snake[1:]:
            return True

        return False


    def _update_ui(self):
        self.view.draw(self)


    def _move(self, action):
        # [straight, right, left]

        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clock_wise[idx] # no change
        elif np.array_equal(action, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx] # right turn r -> d -> l -> u
        else: # [0, 0, 1]
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx] # left turn r -> u -> l -> d

        self.direction = new_dir

        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        self.head = Point(x, y)
