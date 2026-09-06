"""Run with: uv run python -m snake_ai"""
import argparse

import pygame

from .agent import Agent
from .game import SnakeGameAI


def main():
    parser = argparse.ArgumentParser(description="Snake AI learning workspace")

    # Number of games to play. Example: "uv run python -m snake_ai --games 5"
    parser.add_argument("--games", type=int, default=0, help="Stop after N games; 0 runs until closed")

    # Whether to load the window and frame limit or not. Example: "uv run python -m snake_ai --headless"
    parser.add_argument("--headless", action="store_true", help="Train without a window or frame limit")

    # Whether to load previous weights or not. Example: "uv run python -m snake_ai --resume"
    parser.add_argument("--resume", action="store_true", help="Load baseline weights (training counters restart)")

    # Whether to save weights or not. Example: "uv run python -m snake_ai --no-save"
    parser.add_argument("--no-save", action="store_true", help="Do not write checkpoints")

    args = parser.parse_args()

    # Error checking
    if args.games < 0:
        parser.error("--games must be zero or positive")

    agent = Agent(resume=args.resume)
    game = SnakeGameAI(headless=args.headless)
    agent.reset_episode(game)

    record = -1
    total_score = 0
    try:
        while not args.games or agent.n_games < args.games:

            # Short-term training sequence
            state = agent.get_state(game)
            action = agent.get_action(state)
            reward, done, score = game.play_step(action)
            agent.observe_move(game)
            next_state = agent.get_state(game)
            agent.train_short_memory(state, action, reward, next_state, done)
            agent.remember(state, action, reward, next_state, done)

            # Long-term training sequence if game is over
            if done:
                agent.n_games += 1
                agent.train_long_memory()
                if score > record:
                    record = score
                    if not args.no_save:
                        agent.model.save()
                total_score += score
                game.games = agent.n_games
                game.record = record
                game.mean_score = total_score / agent.n_games
                print(f"Game {agent.n_games} | Score {score} | Best {record} | Mean {game.mean_score:.2f}")
                game.reset()
                agent.reset_episode(game)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
