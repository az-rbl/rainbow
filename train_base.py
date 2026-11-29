#!/usr/bin/env python3
"""Baseline DQN (adaptado de Chapter08/01_dqn_basic.py) para CartPole-v1 usando ptan."""

import argparse
from collections import deque
import csv
import dataclasses
import pathlib
import random
import typing as tt

import gymnasium as gym
import numpy as np
import ptan
import torch
import torch.nn as nn
import torch.optim as optim

DEFAULT_SEED = 42


@dataclasses.dataclass
class Hyperparams:
    env_name: str = "CartPole-v1"
    stop_reward: float = 475.0
    solve_window: int = 100
    replay_size: int = 15_000
    replay_initial: int = 500
    target_net_sync: int = 500
    epsilon_start: float = 1.0
    epsilon_final: float = 0.01
    epsilon_frames: int = 3_000
    learning_rate: float = 5e-4
    batch_size: int = 64
    gamma: float = 0.99
    grad_clip_norm: float = 10.0
    max_steps: int = 30_000


class CartPoleDQN(nn.Module):
    """Red Q tipo MLP para el vector de estado 4D de CartPole-v1."""

    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingCartPoleDQN(nn.Module):
    """CartPole Q-network with separate value and advantage streams."""

    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.value = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.advantage = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class StepCounterWrapper(gym.Wrapper):
    """Cuenta interacciones exactas con env.step() sin alterar observaciones ni recompensas."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.total_steps = 0

    def step(self, action):
        self.total_steps += 1
        return self.env.step(action)


def set_seed(seed: int, env: gym.Env) -> None:
    """Fija semillas en Python, NumPy, PyTorch y Gymnasium para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Seed inicial único: evita que ExperienceSource reinicie todos los episodios en el mismo estado.
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)


def unpack_batch(
    batch: tt.List[ptan.experience.ExperienceFirstLast],
) -> tt.Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Desempaqueta un lote de ExperienceFirstLast en arreglos NumPy alineados."""
    states, actions, rewards, dones, next_states = [], [], [], [], []
    for exp in batch:
        states.append(exp.state)
        actions.append(exp.action)
        rewards.append(exp.reward)
        is_done = exp.last_state is None
        dones.append(is_done)
        next_states.append(exp.state if is_done else exp.last_state)
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.int64),
        np.asarray(rewards, dtype=np.float32),
        np.asarray(dones, dtype=bool),
        np.asarray(next_states, dtype=np.float32),
    )


def calc_loss_dqn(
    batch: tt.List[ptan.experience.ExperienceFirstLast],
    net: nn.Module,
    tgt_net: nn.Module,
    gamma: float,
    device: torch.device,
    n_steps: int = 1,
) -> torch.Tensor:
    """Calcula el error Bellman usando descuento de n pasos."""
    states, actions, rewards, dones, next_states = unpack_batch(batch)

    states_v = torch.as_tensor(states, device=device)
    next_states_v = torch.as_tensor(next_states, device=device)
    actions_v = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(-1)
    rewards_v = torch.as_tensor(rewards, device=device)
    done_mask = torch.as_tensor(dones, dtype=torch.bool, device=device)

    state_action_vals = net(states_v).gather(1, actions_v).squeeze(-1)
    with torch.no_grad():
        next_state_vals = tgt_net(next_states_v).max(dim=1)[0]
        next_state_vals[done_mask] = 0.0
        bellman_vals = next_state_vals * (gamma ** n_steps) + rewards_v

    return nn.MSELoss()(state_action_vals, bellman_vals)


def save_rewards_csv(
    path: pathlib.Path,
    records: tt.List[tt.Tuple[int, float, int, int]],
) -> None:
    """Guarda el historial por episodio en formato CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "steps", "total_steps"])
        writer.writerows(records)


@torch.no_grad()
def evaluate_agent(
    env_name: str,
    net: nn.Module,
    device: torch.device,
    seed: int,
    episodes: int = 10,
) -> float:
    """Evalúa la política greedy usando env.reset(seed=...) en cada episodio."""
    eval_env = gym.make(env_name)
    eval_agent = ptan.agent.DQNAgent(
        net, ptan.actions.ArgmaxActionSelector(), device=device
    )
    rewards = []
    was_training = net.training
    net.eval()
    try:
        for ep in range(episodes):
            obs, _ = eval_env.reset(seed=seed + ep)
            ep_reward = 0.0
            done = False
            while not done:
                actions, _ = eval_agent([obs])
                obs, reward, terminated, truncated, _ = eval_env.step(int(actions[0]))
                ep_reward += float(reward)
                done = terminated or truncated
            rewards.append(ep_reward)
    finally:
        eval_env.close()
        if was_training:
            net.train()
    return float(np.mean(rewards))


def train(
    params: Hyperparams,
    seed: int,
    device: torch.device,
    out_path: pathlib.Path,
    stop_on_solve: bool = True,
    model_cls: tt.Type[nn.Module] = CartPoleDQN,
    n_steps: int = 1,
) -> tt.Tuple[bool, int, float]:
    """Entrena una variante DQN sobre CartPole-v1 y escribe el CSV de episodios."""
    if n_steps < 1:
        raise ValueError("n_steps debe ser al menos 1.")
    base_env = gym.make(params.env_name)
    env = StepCounterWrapper(base_env)
    set_seed(seed, env)

    obs_dim = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)

    net = model_cls(obs_dim, n_actions).to(device)
    tgt_net = ptan.agent.TargetNet(net)
    selector = ptan.actions.EpsilonGreedyActionSelector(epsilon=params.epsilon_start)
    epsilon_tracker = ptan.actions.EpsilonTracker(
        selector,
        eps_start=params.epsilon_start,
        eps_final=params.epsilon_final,
        eps_frames=params.epsilon_frames,
    )
    agent = ptan.agent.DQNAgent(net, selector, device=device)

    exp_source = ptan.experience.ExperienceSourceFirstLast(
        env, agent, gamma=params.gamma, steps_count=n_steps, env_seed=None
    )
    buffer = ptan.experience.ExperienceReplayBuffer(
        exp_source, buffer_size=params.replay_size
    )
    optimizer = optim.Adam(net.parameters(), lr=params.learning_rate)

    records: tt.List[tt.Tuple[int, float, int, int]] = []
    recent_rewards: tt.Deque[float] = deque(maxlen=params.solve_window)
    completed_steps = 0
    episode_idx = 0
    iteration = 0
    solved = False

    def collect_finished_episodes() -> bool:
        nonlocal completed_steps, episode_idx, solved
        for ep_reward, ep_steps in exp_source.pop_rewards_steps():
            episode_idx += 1
            completed_steps += int(ep_steps)
            ep_reward_f = float(ep_reward)
            recent_rewards.append(ep_reward_f)
            records.append((episode_idx, ep_reward_f, int(ep_steps), completed_steps))

            mean_100 = float(np.mean(recent_rewards))
            if episode_idx % 20 == 0 or (
                len(recent_rewards) == params.solve_window
                and mean_100 >= params.stop_reward
            ):
                print(
                    f"[seed={seed}] Ep {episode_idx:4d} | steps={completed_steps:6d} "
                    f"| reward={ep_reward_f:5.1f} | avg_{len(recent_rewards)}={mean_100:6.2f} "
                    f"| eps={selector.epsilon:.3f}"
                )

            if (
                len(recent_rewards) == params.solve_window
                and mean_100 >= params.stop_reward
            ):
                solved = True
                if stop_on_solve:
                    return True
        return False

    try:
        buffer.populate(params.replay_initial)
        should_stop = collect_finished_episodes()

        while not should_stop and env.total_steps < params.max_steps:
            buffer.populate(1)
            if collect_finished_episodes():
                break

            iteration += 1
            batch = buffer.sample(params.batch_size)
            optimizer.zero_grad()
            loss_v = calc_loss_dqn(
                batch,
                net,
                tgt_net.target_model,
                gamma=params.gamma,
                device=device,
                n_steps=n_steps,
            )
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), params.grad_clip_norm)
            optimizer.step()

            epsilon_tracker.frame(iteration)
            if iteration % params.target_net_sync == 0:
                tgt_net.sync()
    finally:
        env.close()

    save_rewards_csv(out_path, records)
    final_mean_100 = float(np.mean(recent_rewards)) if recent_rewards else 0.0
    eval_mean = evaluate_agent(params.env_name, net, device=device, seed=seed + 10_000)

    print(
        f"Finalizado [seed={seed}]: episodios={episode_idx}, env_steps={env.total_steps}, "
        f"avg_{len(recent_rewards)}={final_mean_100:.2f}, eval_greedy_10ep={eval_mean:.2f}, "
        f"solved={solved}, csv={out_path}"
    )
    return solved, env.total_steps, final_mean_100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baseline DQN con ptan para CartPole-v1."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semilla aleatoria.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=Hyperparams.max_steps,
        help="Máximo de pasos en el entorno (default: 30000).",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("rewards_base.csv"),
        help="Ruta del archivo CSV de salida (default: rewards_base.csv).",
    )
    parser.add_argument(
        "--dev",
        default="cpu",
        help="Dispositivo PyTorch a utilizar (default: cpu).",
    )
    parser.add_argument(
        "--no-stop-on-solve",
        action="store_true",
        help="No detener el entrenamiento al alcanzar promedio >= 475 en 100 episodios.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    params = Hyperparams(max_steps=args.max_steps)
    train(
        params=params,
        seed=args.seed,
        device=torch.device(args.dev),
        out_path=args.out,
        stop_on_solve=not args.no_stop_on_solve,
    )
