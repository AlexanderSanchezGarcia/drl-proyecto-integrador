"""Verifica que el entorno de desarrollo esté listo.

Uso:  uv run python scripts/check_env.py
"""

import gymnasium as gym
import numpy as np
import torch

ENVS = ["LunarLander-v3", "Acrobot-v1", "MountainCar-v0"]


def random_return(env_id: str, episodes: int = 5, seed: int = 0) -> tuple[float, float]:
    env = gym.make(env_id)
    returns = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        env.action_space.seed(seed + ep)
        done, total = False, 0.0
        while not done:
            obs, r, terminated, truncated, _ = env.step(env.action_space.sample())
            total += float(r)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return float(np.mean(returns)), float(np.std(returns))


def main() -> None:
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"gymnasium {gym.__version__} | torch {torch.__version__} | device disponible: {device}")
    for env_id in ENVS:
        env = gym.make(env_id)
        print(f"\n{env_id}\n  obs:     {env.observation_space}\n  acciones: {env.action_space}")
        env.close()
        mean, std = random_return(env_id)
        print(f"  retorno política aleatoria (5 ep): {mean:.1f} ± {std:.1f}")
    print("\nOK: entorno listo.")


if __name__ == "__main__":
    main()
